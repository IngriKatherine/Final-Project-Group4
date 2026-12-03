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
st.graphviz_chart(f"""
digraph {{
  rankdir=LR; nodesep=0.3; ranksep=0.45;
  node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="{theme.RULE}", fontname="Helvetica",
        fontsize=11, fontcolor="{theme.INK}", margin="0.16,0.08"];
  edge [color="{theme.MUTED}", arrowsize=0.6];
  mk [label="WTI + 12 market drivers\\n{lm['lookback']} days (FRED, Yahoo)"];
  sp [label="WTI + Hormuz supply\\n{sm['lookback']} days (Sentinel-2, AIS)"];
  ch [label="Latest 20-day\\nWTI chart image"];
  l1 [label="Long-memory LSTM\\n{lm['num_layers']} layers x {lm['hidden_size']}", color="{theme.BLUE}"];
  l2 [label="Short-memory LSTM\\n{sm['num_layers']} layer x {sm['hidden_size']}", color="{theme.AQUA}"];
  cn [label="CNN encoder\\n{cfg['model']['chart']['embedding_dim']} neurons", color="{theme.YELLOW}"];
  fu [label="Fusion MLP\\n{cfg['model']['fusion']['hidden_size']} neurons", color="{theme.CRUDE}"];
  out [label="WTI forecasts\\n1, 5 and 20 days ahead", fillcolor="{theme.CRUDE_SOFT}"];
  mk -> l1 -> fu; sp -> l2 -> fu; ch -> cn -> fu; fu -> out;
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
            <dt>Captures</dt><dd>{html.escape(b['role'])}</dd>
          </dl>
        </div>""")

theme.callout("All three branches are trained <strong>together</strong>: one loss, one backward pass, one "
              "gradient-descent step per mini-batch. The network learns how much weight each kind of information "
              "deserves.")

theme.footer(KEY)
