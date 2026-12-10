"""Slide 3, Our approach: three kinds of information, one dual-memory network, three forecasts. The roadmap:
each of the next three slides opens one of the input boxes."""
import html

import streamlit as st

import content
import loaders as L
import theme

KEY = "03_approach"
theme.header(KEY)

cfg = L.config()
lm, sm = cfg["model"]["long_memory"], cfg["model"]["short_memory"]
chart_on = cfg["model"]["chart"].get("enabled", True)
td = lm.get("tdnn", {})
NL = r"\n"                                         # line break inside a graphviz label (backslash + n)
sup, chart, dem = content.INPUTS
if lm.get("type", "lstm") == "tdnn":
    long_label = NL.join(["Long memory", f"TDNN, {len(td.get('dilations', []))} layers", f"{lm['lookback']} days"])
else:
    long_label = NL.join(["Long memory", f"LSTM, {lm['num_layers']} layers", f"{lm['lookback']} days"])
dash = "" if chart_on else ', style="rounded,filled,dashed"'


def inp(item: dict) -> str:
    return (f'label="{item["n"]}. {item["name"]}", fillcolor="{item["color"]}", fontcolor="#FFFFFF", '
            f'color="{item["color"]}", fontsize=13, penwidth=2')


st.graphviz_chart(f"""
digraph {{
  rankdir=LR; nodesep=0.35; ranksep=0.55;
  node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="{theme.RULE}", fontname="Helvetica",
        fontsize=11, fontcolor="{theme.INK}", margin="0.18,0.1"];
  edge [color="{theme.MUTED}", arrowsize=0.6];
  s1 [{inp(sup)}];
  s2 [{inp(chart)}{dash}];
  s3 [{inp(dem)}];
  sh [label="Short memory{NL}LSTM, {sm['lookback']} days", color="{sup['color']}"];
  cn [label="Chart encoder{NL}CNN{'' if chart_on else NL + '(tested, off)'}", color="{chart['color']}"{dash}];
  lo [label="{long_label}", color="{dem['color']}"];
  fu [label="Fusion layer{NL}MLP", color="{theme.CRUDE}"];
  out [label="WTI forecasts{NL}1 day, 1 week, 1 month", fillcolor="{theme.CRUDE_SOFT}"];
  s1 -> sh -> fu; s3 -> lo -> fu; fu -> out;
  s2 -> cn -> fu [style={'solid' if chart_on else 'dashed'}];
}}""", width="stretch")

cols = st.columns(len(content.INPUTS), gap="medium")
for col, item in zip(cols, content.INPUTS):
    with col:
        st.html(f"""
        <div class="family" style="--fam:{item['color']}">
          <div class="name">{item['n']}. {html.escape(item['name'])}</div>
          <dl>
            <dt>What</dt><dd>{html.escape(item['what'])}</dd>
            <dt>Feeds</dt><dd>{html.escape(item['feeds'])}</dd>
          </dl>
        </div>""")
        if item["slide"] in theme.PAGES:
            nxt = next(s for s in content.SLIDES if s["key"] == item["slide"])
            st.page_link(theme.PAGES[item["slide"]], label=f"Opens on slide {nxt['nav']}",
                         icon=":material/arrow_forward:")

theme.callout("All three feed <strong>one dual-memory network</strong>, trained with the methods from class: "
              "forward pass, backpropagation, gradient descent. Each of the next three slides opens one of these "
              "boxes.")

theme.footer(KEY)
