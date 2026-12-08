"""Our approach: one network, three branches, one fusion layer, three forecasts."""
import html

import streamlit as st

import content
import loaders as L
import theme

KEY = "03_approach"
theme.header(KEY)

cfg = L.config()
lm, sm = cfg["model"]["long_memory"], cfg["model"]["short_memory"]
ga, chart_on = cfg["model"].get("gamma", {}), cfg["model"]["chart"].get("enabled", True)
td = lm.get("tdnn", {})
NL = r"\n"                                         # line break inside a graphviz label (backslash + n)
supply_form = "levels" if cfg["data"].get("inputs", {}).get("supply", "growth") == "level" else "growth"
if lm.get("type", "lstm") == "tdnn":
    reach = 1 + (td.get("kernel_size", 3) - 1) * sum(td.get("dilations", [1]))
    long_label = NL.join(["Long memory: DTDNN", f"{len(td.get('dilations', []))} layers of tapped delay lines",
                          f"reach {reach} days"])
else:
    long_label = NL.join(["Long memory: LSTM", f"{lm['num_layers']} layers x {lm['hidden_size']}"])
off = f'style="rounded,dashed", fontcolor="{theme.MUTED}"'
chart_style, chart_note = ("", "") if chart_on else (off, NL + "(off: no gain)")
gamma_on = ga.get("enabled", False)
gamma_style, gamma_note = ("", "") if gamma_on else (off, NL + "(experiment)")
st.graphviz_chart(f"""
digraph {{
  rankdir=LR; nodesep=0.3; ranksep=0.45;
  node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="{theme.RULE}", fontname="Helvetica",
        fontsize=11, fontcolor="{theme.INK}", margin="0.16,0.08"];
  edge [color="{theme.MUTED}", arrowsize=0.6];
  mk [label="Daily growth of WTI + 12 drivers{NL}{lm['lookback']} days (FRED, Yahoo)"];
  sp [label="WTI growth + Hormuz supply ({supply_form}){NL}{sm['lookback']} days (Sentinel-2, AIS)"];
  ch [label="Latest 20-day{NL}WTI chart image", {chart_style}];
  l1 [label="{long_label}", color="{theme.BLUE}"];
  l2 [label="Short memory: LSTM{NL}{sm['num_layers']} layer x {sm['hidden_size']}", color="{theme.AQUA}"];
  cn [label="CNN encoder{NL}{cfg['model']['chart']['embedding_dim']} neurons{chart_note}", color="{theme.YELLOW}", {chart_style}];
  gm [label="Gamma memory{NL}{ga.get('lookback', 1000)} days{gamma_note}", color="{theme.PURPLE}", {gamma_style}];
  fu [label="Fusion MLP{NL}{cfg['model']['fusion']['hidden_size']} neurons", color="{theme.CRUDE}"];
  out [label="Growth forecasts 1, 5, 20 days{NL}-> WTI price P(t) exp(g)", fillcolor="{theme.CRUDE_SOFT}"];
  mk -> l1 -> fu; sp -> l2 -> fu; fu -> out;
  ch -> cn -> fu [style={'solid' if chart_on else 'dashed'}];
  mk -> gm -> fu [style={'solid' if gamma_on else 'dashed'}];
}}""", width="stretch")

cols = st.columns(len(content.BRANCHES), gap="medium")
for col, b in zip(cols, content.BRANCHES):
    with col:
        st.html(f"""
        <div class="family" style="--fam:{b['color']}">
          <div class="name">{html.escape(b['name'])}</div>
          <div class="models">{html.escape(b['net'])}, {html.escape(b['window'])}</div>
          <dl>
            <dt>Reads</dt><dd>{html.escape(b['inputs'])}</dd>
            <dt>Captures</dt><dd>{html.escape(L.fill(b['role']))}</dd>
          </dl>
        </div>""")

theme.callout("The branches are trained <strong>together</strong>: one performance index, one backward pass, one "
              "gradient-descent step per minibatch. The network learns how much weight each kind of information "
              "deserves. Dashed boxes are switched off (chart) or still being tested (gamma memory).")

theme.footer(KEY)
