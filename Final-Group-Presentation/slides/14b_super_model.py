"""The result: our WTI forecast for 2026, made by combining every model and every input (market drivers,
SHAP picks, Hormuz satellite and AIS supply). Reads Code/FINAL MODEL/results (f00-f02).
How it is built and the model-by-model scoreboard are kept in expanders for questions."""
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme

KEY = "14b_super_model"
theme.header(KEY)

SHOCK = pd.Timestamp("2026-02-28")
fcfg = L.final_config()
fm = L.final_metrics()
members = fcfg.get("members", [])
final = fcfg.get("ensemble", {}).get("final", "online_inverse_mse")
window_n = fcfg.get("ensemble", {}).get("online_window", 120)


def mark_shock(fig: go.Figure):
    """Dashed line + label at 28 Feb 2026 (label added separately: plotly cannot annotate a Timestamp vline)."""
    fig.add_vline(x=SHOCK, line=dict(color=theme.INK_2, width=1, dash="dash"))
    fig.add_annotation(x=SHOCK, y=1, yref="paper", text="Hormuz shock", showarrow=False, xanchor="right",
                       yanchor="bottom", font=dict(color=theme.INK_2, size=12))


if fm.empty:
    theme.pending("The forecast has not been run yet. On the GPU machine:",
                  'cd "FINAL MODEL"\npython f00_data.py\npython f01_base_forecasts.py\npython f02_ensemble.py\n'
                  "# then copy FINAL MODEL/results to this machine")
    theme.footer(KEY)
    st.stop()

# --- controls -------------------------------------------------------------------------------------
hs = sorted(fm.horizon.unique())
c1, c2 = st.columns([1, 1.4])
h = c1.segmented_control("Forecast horizon", hs, default=hs[0], required=True, key="h_super",
                         format_func=lambda x: {1: "1 day", 5: "1 week (5 days)", 20: "1 month (20 days)"}.get(
                             x, f"{x} days"))
windows = {"test": "All of 2026", "since_2026-02-28": "From the Hormuz shock (28 Feb)"}
win = c2.segmented_control("Period", [w for w in windows if w in set(fm.window)], default="test", required=True,
                           key="w_super", format_func=windows.get)

# --- the accuracy of the forecast, in numbers -----------------------------------------------------
r = fm[(fm.is_final) & (fm.horizon == h) & (fm.window == win)].iloc[0]
sig = r.DM_vs_RW < 0 and r.p_vs_RW < 0.05
theme.figures([
    (f"${r.RMSE:.2f}", "typical error per barrel (RMSE)"),
    (f"${r.MAE:.2f}", "average absolute error (MAE)"),
    (f"{r.DirAcc:.0%}", "of moves called in the right direction"),
    (f"{r.Skill:+.1f}%", "vs. 'no change' (RMSE)" + ("" if sig else ", not significant")),
])

# --- the forecast ---------------------------------------------------------------------------------
p = L.final_predictions(h)
if p is not None:
    p = p[p.period == "test"]
    if win != "test":
        p = p[p.target_date >= SHOCK]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p.target_date, y=p.true_price, name="Actual WTI", mode="lines",
                             line=dict(color=theme.INK, width=2),
                             hovertemplate="Actual: $%{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=p.target_date, y=p[final], name="Our forecast", mode="lines",
                             line=dict(color=theme.CRUDE, width=2),
                             hovertemplate="Forecast: $%{y:.2f}<extra></extra>"))
    if win == "test":
        mark_shock(fig)
    fig.update_layout(hovermode="x unified", yaxis_title="USD per barrel", legend=dict(orientation="h", y=1.08, x=0))
    theme.show(fig, height=420)
    st.caption(f"Each point is the forecast made {h} business day{'s' if h > 1 else ''} before that date, using only "
               f"data known then. {len(members) or 17} models are combined; each model's weight follows its errors "
               f"over the last {window_n} forecasts already known. No model saw 2026 before the test.")

# --- for questions: how it is built, and every model ----------------------------------------------
with st.expander("How the forecast is built: who it trusts", icon=":material/hub:"):
    input_sets = sorted({m["inputs"] for m in members if m["model"] in ("lstm", "gru")})
    st.html(f"""<ol style="margin:.2rem 0 .6rem 1.1rem;line-height:1.55">
      <li><strong>{len(members) or 17} models forecast the same day:</strong> random walk, ARIMA, ARIMAX, LSTM, GRU and
          the chart-image CNN; the networks read {len(input_sets) or 6} input sets, from price only to every market
          driver plus the Hormuz satellite and AIS supply series.</li>
      <li><strong>Each model gets a weight</strong> of 1 / (squared error over its last {window_n} forecasts whose
          date has passed), so there is no look-ahead.</li>
      <li><strong>The forecast</strong> is the weighted average of their forecast returns, turned back into a price.</li>
    </ol>""")
    w = L.final_online_weights(h)
    if w is not None:
        w = w.set_index("origin_date")
        w = w[w.index >= L.final_split()[2] - pd.Timedelta(days=90)]
        fam = w.T.groupby(L.member_family).sum().T
        fam = fam[[f for f in L.MEMBER_FAMILIES.values() if f in fam]]            # fixed order, never by rank
        colors = [theme.BLUE, theme.ORANGE, theme.AQUA, theme.YELLOW]
        fig = go.Figure()
        for (name, col), color in zip(fam.items(), colors):
            fig.add_trace(go.Scatter(x=fam.index, y=100 * col, name=name, mode="lines", stackgroup="w",
                                     line=dict(color=color, width=0.5), fillcolor=theme.rgba(color, 0.75),
                                     hovertemplate=f"{html.escape(name)}: %{{y:.0f}}%<extra></extra>"))
        mark_shock(fig)
        fig.update_layout(hovermode="x unified", yaxis=dict(title="Share of the forecast (%)", range=[0, 100]),
                          legend=dict(orientation="h", y=1.12, x=0))
        theme.show(fig, height=330)
        last = w.iloc[-1].sort_values(ascending=False)
        st.dataframe(pd.DataFrame({"Model": last.index.map(L.member_label),
                                   "Family": last.index.map(L.member_family), "Latest weight": last.values}),
                     hide_index=True, width="stretch", height=240,
                     column_config={"Latest weight": st.column_config.ProgressColumn(
                         format="%.3f", min_value=0, max_value=float(last.max()))})

with st.expander("Every model and way of combining, scored on the same days", icon=":material/leaderboard:"):
    d = fm[(fm.horizon == h) & (fm.window == win) & (fm.model != "rw_price_only")].sort_values("Skill", ascending=False)
    color = [theme.CRUDE if f else theme.BLUE if k == "ensemble" else theme.MUTED for f, k in zip(d.is_final, d.kind)]
    fig = go.Figure(go.Bar(x=d.Skill, y=d.label, orientation="h", marker_color=color,
                           hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=theme.INK, width=1))
    fig.update_layout(xaxis_title="% lower RMSE than 'no change' (right of 0 is better)",
                      yaxis=dict(autorange="reversed"), bargap=0.25)
    theme.show(fig, height=70 + 22 * len(d))
    st.caption("Orange: our forecast. Blue: other ways to combine the models. Grey: single models.")
    st.dataframe(d[["label", "kind", "RMSE", "DirAcc", "Skill", "DM_vs_RW", "p_vs_RW"]], hide_index=True,
                 width="stretch",
                 column_config={"label": "Model", "kind": "Type",
                                "RMSE": st.column_config.NumberColumn("RMSE $", format="%.2f"),
                                "DirAcc": st.column_config.NumberColumn("Direction", format="%.2f"),
                                "Skill": st.column_config.NumberColumn("Skill %", format="%+.1f"),
                                "DM_vs_RW": st.column_config.NumberColumn("DM vs RW", format="%+.2f"),
                                "p_vs_RW": st.column_config.NumberColumn("p", format="%.3f")})

theme.footer(KEY)
