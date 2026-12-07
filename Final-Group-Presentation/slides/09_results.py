"""Results: the performance index on the 2026 test year and the forecasts against the actual price."""
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme

KEY = "09_results"
theme.header(KEY)

m = L.test_metrics()
if m is None:
    theme.pending("No test results yet.", "python -m main_model.train\npython -m main_model.test")
    theme.footer(KEY)
    st.stop()

idx = L.config()["training"]["performance_index"]
theme.figures([(f"{v:.2f}" if idx != "dir_acc" else f"{v:.0%}",
                f"{L.METRIC_LABELS[idx]}, {h} day{'s' if h > 1 else ''} ahead")
               for h, v in zip(m.horizon, m[idx])])

h = st.segmented_control("Horizon", list(m.horizon), default=int(m.horizon.iloc[0]), required=True,
                         format_func=lambda x: f"{x} day" + ("s" if x > 1 else ""))
p = L.test_predictions(h)
fig = go.Figure()
fig.add_trace(go.Scatter(x=p.target_date, y=p.true_price, name="WTI", line=dict(color=theme.INK, width=1.6)))
fig.add_trace(go.Scatter(x=p.target_date, y=p.pred_price, name=f"forecast made {h} day(s) earlier",
                         line=dict(color=theme.CRUDE, width=1.6)))
fig.add_vline(x=L.HORMUZ_CLOSURE, line=dict(color=theme.MUTED, dash="dash"))
fig.add_annotation(x=L.HORMUZ_CLOSURE, y=1, yref="paper", text="Strait of Hormuz closed", showarrow=False,
                   xanchor="left")
fig.update_layout(yaxis_title="USD per barrel", hovermode="x unified", legend=dict(orientation="h", y=-0.15))
theme.show(fig, height=420)

rw = L.random_walk_rmse(list(m.horizon))
if rw is not None:
    m = m.assign(rmse_rw=rw, vs_rw=lambda x: x.rmse_usd / x.rmse_rw - 1)
st.dataframe(m.rename(columns={**L.METRIC_LABELS, "rmse_rw": "RMSE random walk", "vs_rw": "RMSE vs random walk"})
             .style.format(precision=3).format({"RMSE vs random walk": "{:+.1%}"}, na_rep="-"),
             hide_index=True, width="stretch")
st.caption("All metrics in price terms on the 2026 forecasts. Directional accuracy ignores days the price did not "
           "move (holidays carried forward).")

with st.expander("Details: other networks on the same 2026 forecasts"):
    ct = L.combo_table()
    if ct is not None:
        st.dataframe(ct.sort_values("test 2026").style.format(precision=3), width="stretch")
    st.caption("Mean price RMSE over the three horizons (USD/bbl), 6 seeds per network; LSTM + TDNN = average of "
               "the two forecasts. Sorted by test. The best network on 2025 validation is not the best on 2026: "
               "the reason for the rolling-window selection on the Training slide. main_model/combo_experiments.py.")

theme.footer(KEY)
