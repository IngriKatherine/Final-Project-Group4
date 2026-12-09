"""Annex (backup for questions): the futures-curve model, as a price input and as a volatility forecaster.

Reads Code/results/curve/vol_test/ (input_models/curve/kim_vol_test.py, PR #34) and
Code/results/rolling_select/kalman_check.csv (main_model/kalman_check.py), so a rerun updates the slide.
Forecast loss for volatility is QLIKE (Patton 2011): lower is better, robust to noise in realised variance.
"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme

KEY = "12_volatility"
theme.header(KEY)

pooled, by_year, kal = L.vol_pooled(), L.vol_by_year(), L.kalman_check()
v = L.note_values()

theme.figures([
    (v.get("kalman_score", "-"), "price RMSE with the curve inputs (rolling years)"),
    (v.get("vol_heston_h20", "-"), "lower 20-day volatility loss than our network"),
    (v.get("vol_har_years_h20", "-"), "rolling years better than HAR at 20 days"),
])

SERIES = [  # key in the result files, label, colour (fixed order, the deck's categorical slots)
    ("k3v_scaled", "Curve model", theme.BLUE),
    ("heston", "Our network, volatility head", theme.ORANGE),
    ("garch", "GARCH(1,1)", theme.AQUA),
    ("har", "HAR", theme.YELLOW),
]
NAMES = {"heston": "Our network, volatility head", "free": "Our network, free volatility heads",
         "har": "HAR", "garch": "GARCH(1,1)", "naive": "Naive (last 22 days)"}

tab_vol, tab_price = st.tabs(["Size of moves (volatility)", "Price input"])

with tab_vol:
    if pooled is None or by_year is None:
        theme.pending("The volatility test results are not in Code/results yet.",
                      "python -u -m main_model.heston_experiments && python -m input_models.curve.kim_vol_test")
    else:
        h = st.segmented_control("Horizon", [1, 5, 20], default=20, format_func=lambda x: f"{x} day" + ("s" if x > 1 else ""),
                                 key="vol_h") or 20
        d = by_year[by_year.horizon == h].copy()
        d["year"] = d.period.str[:4].astype(int)
        fig = go.Figure()
        for k, name, col in SERIES:
            fig.add_scatter(x=d.year, y=d[f"QLIKE {k}"], name=name, mode="lines+markers",
                            line=dict(color=col, width=2), marker=dict(size=8, color=col,
                                                                       line=dict(color=theme.SURFACE, width=2)),
                            hovertemplate=f"{name}<br>%{{x}}: %{{y:.3f}}<extra></extra>")
        # Direct labels for the two series the slide is about, where they are furthest apart (rolling years);
        # GARCH and HAR run close to the curve model, so the legend names them.
        roll = d[d.year < 2026]
        gap = np.log(roll["QLIKE heston"]) - np.log(roll["QLIKE k3v_scaled"])
        at = roll.loc[gap.idxmax()]
        for k, name, yshift in (("heston", "Our network", 14), ("k3v_scaled", "Curve model", -14)):
            fig.add_annotation(x=at.year, y=np.log10(at[f"QLIKE {k}"]), text=name, showarrow=False, yshift=yshift,
                               font=dict(size=12, color=theme.INK_2))
        fig.add_vrect(x0=2025.5, x1=2026.5, fillcolor=theme.SPLIT_FILL["test"], line_width=0, layer="below",
                      annotation_text="2026, seen", annotation_position="top left",
                      annotation_font=dict(size=11, color=theme.INK_2))
        ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5) if d.filter(like="QLIKE").min().min() / 2 < t
                 < d.filter(like="QLIKE").max().max() * 2]
        fig.update_yaxes(type="log", title=f"forecast loss, {h}-day volatility (QLIKE, log scale)",
                         tickvals=ticks, ticktext=[f"{t:g}" for t in ticks])
        fig.update_xaxes(dtick=1, range=[2018.6, 2026.6], title=None)
        fig.update_layout(hovermode="x unified", margin=dict(r=12))
        theme.show(fig, height=380, key="vol_years")

        p = pooled[(pooled.horizon == h) & pooled.key.isin(list(NAMES))].copy()
        p["Benchmark"] = p.key.map(NAMES)
        p["Curve model's loss vs this"] = p["k3v_scaled vs this %"]
        p["Years curve model better"] = [f"{int(a)}/{int(b)}" for a, b in zip(p["years k3v_scaled better"], p.years)]
        p["p (Diebold-Mariano)"] = p["p DM"]
        t = p.set_index("Benchmark")[["Curve model's loss vs this", "Years curve model better", "p (Diebold-Mariano)"]]
        st.dataframe(t.style.format({"Curve model's loss vs this": "{:+.0f}%", "p (Diebold-Mariano)": "{:.3f}"}),
                     width="stretch")
        st.caption("Rolling years 2019-2025: each year the curve model is refitted on 2000 to two years before and "
                   "every model forecasts that year's realised variance; 2026 is shown but not used. Negative = the "
                   "curve model's loss is lower. Against HAR, GARCH and naive the p-values are Holm-corrected in "
                   "Code/results/curve/vol_test/summary.md, and none is below 0.05.")

with tab_price:
    if kal is None:
        theme.pending("The price comparison is not in Code/results yet.",
                      "python -m main_model.kalman_check --base supply_level_layer_tdnn growth_layer_tdnn "
                      "in_level_deep_tdnn")
    else:
        k = kal.copy()
        k["Model"] = k.base
        k["Horizon"] = k.horizon.map(lambda x: f"{x} days")
        k["RMSE change with curve inputs"] = k.change_pct
        k["Years better"] = k.years_better
        k["p (Diebold-Mariano, Holm)"] = k.DM_p_holm
        t = k.set_index(["Model", "Horizon"])[["RMSE change with curve inputs", "Years better",
                                               "p (Diebold-Mariano, Holm)"]]
        sty = (t.style.format({"RMSE change with curve inputs": "{:+.1f}%", "p (Diebold-Mariano, Holm)": "{:.2f}"})
               .map(lambda x: f"color: {'#8E1F17' if x > 0.5 else '#0B5E36' if x < -0.5 else theme.INK_2}",
                    subset=["RMSE change with curve inputs"]))
        st.dataframe(sty, width="stretch")
        st.caption("The curve model's states (short-term factor, long-term factor, probability of the high-volatility "
                   "regime, weekly change of the price level) added to the long memory of the three best models of "
                   "the rolling ranking, refitted for every rolling year with only past data. Positive = worse.")

st.subheader("What the curve model says")
st.markdown(
    f"- **It does not help the price forecast.** Added as inputs, the RMSE gets worse ({v.get('kalman_score', '-')} "
    f"on the best model, {v.get('kalman_h20', '-')} at 20 days), mostly in 2022.\n"
    f"- **It forecasts the size of moves well.** At 20 days its loss is {v.get('vol_heston_h20', '-')} lower than "
    "our network's volatility head, and the network breaks down in 2020-2022 where the curve model does not.\n"
    f"- **It is on par with the classic volatility models.** {v.get('vol_har_h20', '-')} lower loss than HAR and "
    f"{v.get('vol_garch_h20', '-')} lower than GARCH at 20 days; not statistically significant.\n"
    "- **Use:** an uncertainty band around the price forecast, not a better price forecast.")

theme.footer(KEY)
