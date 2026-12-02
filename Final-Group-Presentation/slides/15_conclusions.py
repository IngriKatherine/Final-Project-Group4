"""Conclusions: how good the forecast is at each horizon, limitations, next steps, references, questions."""
import html

import streamlit as st

import content
import loaders as L
import theme

KEY = "15_conclusions"
theme.header(KEY)

HORIZON = {1: "1 day ahead", 5: "1 week ahead", 20: "1 month ahead"}

st.subheader("Our forecast of 2026, in one line per horizon")
fm = L.final_metrics()
fin = fm[(fm.is_final) & (fm.window == "test")].sort_values("horizon") if not fm.empty else fm
if fin.empty:
    theme.pending("The forecast has not been run yet.",
                  'cd "FINAL MODEL"\npython f00_data.py\npython f01_base_forecasts.py\npython f02_ensemble.py')
else:
    for r in fin.itertuples():
        sig = r.DM_vs_RW < 0 and r.p_vs_RW < 0.05
        vs = ("better than" if r.Skill > 0 else "worse than") + " 'no change'"
        st.html(f"""<div style="padding:.6rem 0;border-bottom:1px solid {theme.RULE}">
          <strong>{HORIZON.get(r.horizon, f"{r.horizon} days ahead")}:</strong>
          typically off by <strong>${r.RMSE:.2f}</strong> per barrel (RMSE),
          {abs(r.Skill):.1f}% {vs}{"" if sig else " (not significant)"};
          {r.DirAcc:.0%} of moves called in the right direction.</div>""")
    theme.callout("Oil prices stay close to a random walk even through the 2026 Hormuz shock: combining every model "
                  "and every input gives a forecast about as good as 'no change' at 1 day and 1 week, and worse at "
                  "1 month, where the networks drift. The Hormuz supply series is in the best single networks at "
                  "1 day and 1 week.")

st.text_area("Our answer (type it in before presenting; it is not saved)",
             placeholder="e.g. Our 2026 forecast is about as accurate as 'no change' at short horizons ...",
             height=90, key="answer")

a, b = st.columns(2, gap="large")
with a:
    st.subheader("Limitations")
    for x in content.LIMITATIONS:
        st.markdown(f"- {x}")
with b:
    st.subheader("Next steps")
    for x in content.FUTURE_WORK:
        st.markdown(f"- {x}")

with st.expander("References", icon=":material/menu_book:"):
    for i, r in enumerate(content.REFERENCES, 1):
        st.markdown(f"{i}. {r}")

st.space("medium")
st.html(f"""<div class="title-hero"><h1 style="max-width:none">Questions?</h1>
<div class="by">{html.escape(content.GROUP)}: {" &middot; ".join(f"<strong>{html.escape(n)}</strong>" for n in content.TEAM)}<br>
Code and results: <a href="{html.escape(content.REPO_URL)}" target="_blank">{html.escape(content.REPO_URL)}</a></div></div>""")

theme.footer(KEY)
