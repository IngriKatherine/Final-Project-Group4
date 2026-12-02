"""Our approach: one goal, four model families, and how they combine into one forecast."""
import html

import streamlit as st

import content
import loaders as L
import theme

KEY = "03_approach"
theme.header(KEY)

st.html(f'<div class="callout"><p class="question">{html.escape(content.GOAL)}</p></div>')

cols = st.columns(len(content.FAMILIES), gap="medium")
for col, fam in zip(cols, content.FAMILIES):
    done = any(any(L.CODE_DIR.glob(p)) for p in fam["files"])
    chip = theme.verdict("yes", "results in") if done else theme.verdict("pending", "in progress")
    who = content.ROLES.get(fam["key"], "")
    with col:
        st.html(f"""
        <div class="family" style="--fam:{fam['color']}">
          <div class="name">{html.escape(fam['name'])} {chip}</div>
          <div class="models">{html.escape(fam['models'])}</div>
          <dl>
            <dt>Reads</dt><dd>{html.escape(fam['input'])}</dd>
            <dt>Forecasts</dt><dd>{html.escape(fam['output'])}</dd>
          </dl>
          <div class="who">{html.escape(who) if who and not who.startswith('[') else ''}</div>
        </div>""")

st.subheader("One price, four views of it")
st.graphviz_chart(f"""
digraph {{
  rankdir=LR; nodesep=0.22; ranksep=0.35;
  node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="{theme.RULE}", fontname="Helvetica",
        fontsize=11, fontcolor="{theme.INK}", margin="0.16,0.07"];
  edge [color="{theme.MUTED}", arrowsize=0.6];
  px [label="WTI / Brent\\nprice history"];
  mk [label="12 market drivers\\n(dollar, rates, VIX, ...)"];
  img [label="Price window\\ndrawn as an image"];
  s2 [label="Sentinel-2 images\\nStrait of Hormuz"];
  pw [label="IMF PortWatch\\ntanker transits (labels)"];
  st [label="Random walk\\nARIMA / ARIMAX", color="{theme.BASELINE_COLORS['arima']}"];
  rn [label="LSTM / GRU", color="{theme.BLUE}"];
  ic [label="Image CNN\\n(up or down?)", color="{theme.YELLOW}"];
  sc [label="Ship-detector CNN\\noil-supply series", color="{theme.AQUA}"];
  ens [label="Combined, weighted by\\nrecent accuracy", color="{theme.CRUDE}"];
  fc [label="One WTI forecast\\ntested on 2026", fillcolor="{theme.CRUDE_SOFT}"];
  px -> st; mk -> st; px -> rn; mk -> rn; px -> img -> ic; s2 -> sc; pw -> sc;
  sc -> st [label=" supply", fontsize=10]; sc -> rn [label=" supply", fontsize=10];
  st -> ens; rn -> ens; ic -> ens; ens -> fc;
}}""", width="stretch")
st.caption("The forecast is scored on 2026, which no model saw while training, against the benchmark every "
           "model must beat: the random walk ('tomorrow's price equals today's').")

theme.footer(KEY)
