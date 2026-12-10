"""Slide 6, Demand variables and the full model: the daily demand inputs, the dual-memory network with the TDNN
highlighted, its weights, and the key training choices. Equations sit in an expander, in Hagan & Jafari notation."""
import plotly.graph_objects as go
import streamlit as st

import loaders as L
import theme

KEY = "06_model"
theme.header(KEY)

cfg = L.config()
lm, sm, fu = cfg["model"]["long_memory"], cfg["model"]["short_memory"], cfg["model"]["fusion"]
td = lm.get("tdnn", {})
is_tdnn = lm.get("type", "lstm") == "tdnn"
reach = 1 + (td.get("kernel_size", 3) - 1) * sum(td.get("dilations", [1]))
pc = L.param_counts()
total = sum(pc.values())
long_name = next(iter(pc))


def lstm_params(n_in, h, layers):
    return sum(4 * h * ((n_in if i == 0 else h) + h) + 8 * h for i in range(layers))


# the same network with an LSTM long memory, for the "half the size" comparison
total_lstm = total - pc[long_name] + lstm_params(len(L.market_columns()), lm["hidden_size"], lm["num_layers"])

st.subheader("Demand variables (daily, from FRED and Yahoo Finance)")
theme.chips([L.label(c) for c in L.market_columns() if c != "WTI"])

left, right = st.columns([1.25, 1], gap="large")
with left:
    NL = r"\n"
    long_lbl = (f"LONG MEMORY: TDNN{NL}{len(td.get('dilations', []))} layers, reach {reach} days" if is_tdnn
                else f"LONG MEMORY: LSTM{NL}{lm['num_layers']} layers")
    st.graphviz_chart(f"""
    digraph {{
      rankdir=LR; nodesep=0.3; ranksep=0.5;
      node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="{theme.RULE}", fontname="Helvetica",
            fontsize=11, fontcolor="{theme.INK}", margin="0.16,0.08"];
      edge [color="{theme.MUTED}", arrowsize=0.6];
      a [label="WTI + demand variables{NL}last {lm['lookback']} trading days"];
      b [label="WTI + satellite supply{NL}last {sm['lookback']} trading days"];
      l [label="{long_lbl}", fillcolor="{theme.BLUE}", fontcolor="#FFFFFF", color="{theme.BLUE}", penwidth=2,
         fontsize=12];
      s [label="Short memory: LSTM{NL}{sm['num_layers']} layer x {sm['hidden_size']}", color="{theme.AQUA}"];
      f [label="Fusion MLP{NL}{fu['hidden_size']} neurons", color="{theme.CRUDE}"];
      o [label="Forecasts{NL}1, 5, 20 days ahead", fillcolor="{theme.CRUDE_SOFT}"];
      a -> l -> f; b -> s -> f; f -> o;
    }}""", width="stretch")
    st.markdown(
        f"- **Long memory, TDNN (our best architecture):** a {len(td.get('dilations', []))}-layer time-delay "
        f"network looks at {lm['lookback']} trading days of WTI and the demand variables. Dilated convolutions let "
        f"it cover a full year; the whole network has only **{total:,} weights**, about half the "
        f"{total_lstm:,} of the same network with an LSTM long memory.\n"
        f"- **Short memory, LSTM:** the last {sm['lookback']} days of WTI with the satellite supply series.\n"
        "- **Fusion layer:** a small MLP combines both and outputs three forecasts: 1, 5 and 20 days ahead.")

with right:
    fig = go.Figure(go.Bar(x=list(pc.values()), y=list(pc.keys()), orientation="h",
                           marker_color=[theme.BLUE, theme.AQUA, theme.YELLOW, theme.CRUDE][:len(pc) - 1] + [theme.CRUDE],
                           text=[f"{v:,}" for v in pc.values()], textposition="outside",
                           hovertemplate="%{y}: %{x:,} weights<extra></extra>"))
    fig.update_layout(xaxis_title=f"Weights (total {total:,})", yaxis=dict(autorange="reversed"),
                      showlegend=False, margin=dict(r=60))
    fig.update_xaxes(range=[0, max(pc.values()) * 1.3])
    theme.show(fig, height=200)

    st.markdown("**Key training choices**")
    st.markdown(
        "- Predict **daily log growth**, not the price level (the price is close to a unit root), then turn it "
        "back into a price.\n"
        "- Scale inputs with **training-set statistics** and cap them at ±5 standard deviations.\n"
        f"- **{cfg['training']['optimizer'].capitalize()}**, gradient clipping and early stopping.")

with st.expander("The equations (Hagan & Jafari notation)"):
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**TDNN: a tapped delay line between every layer**")
        st.latex(r"""\begin{aligned}
            a^{1}(t) &= \mathrm{relu}\big(IW^{1}_{0}\,p(t) + IW^{1}_{1}\,p(t-1) + IW^{1}_{2}\,p(t-2) + b^{1}\big)\\
            a^{l}(t) &= \mathrm{relu}\big(\textstyle\sum_{k=0}^{2} LW^{l,l-1}_{k}\,a^{l-1}(t-k\,d_l) + b^{l}\big),
            \quad d_l = 2^{\,l-1}
            \end{aligned}""")
        st.caption(f"Dilations {td.get('dilations')}: the last layer sees {reach} days.")
    with c2:
        st.markdown("**LSTM: gates decide what to keep**")
        st.latex(r"""\begin{aligned}
            c(t) &= f(t)\odot c(t-1) + i(t)\odot \tilde{c}(t)\\
            a(t) &= o(t)\odot \mathrm{tansig}(c(t))
            \end{aligned}""")
        st.caption("i, f and o are the input, feedback (forget) and output gates, each between 0 and 1.")

theme.footer(KEY)
