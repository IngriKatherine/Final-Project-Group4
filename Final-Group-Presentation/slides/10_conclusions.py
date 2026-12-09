"""Conclusions: the result, limitations, next steps, references."""
import streamlit as st

import content
import loaders as L
import theme

KEY = "10_conclusions"
theme.header(KEY)

m = L.test_metrics_seeds()              # 3-seed average, as in the README and the report
if m is not None:
    st.subheader("The forecast on 2026 in one line per horizon (3 seeds)")
    rw = list(m.rmse_rw)
    for r, b in zip(m.itertuples(), rw):
        vs = (f", {'below' if r.rmse_usd < b else 'above'} the random walk's ${b:.2f} ({r.rmse_usd / b - 1:+.1%})"
              if b else "")
        st.write(f"- **{int(r.horizon)} day{'s' if r.horizon > 1 else ''} ahead:** typical error "
                 f"${r.rmse_usd:.2f} per barrel (RMSE){vs}; direction right {r.dir_acc:.0%} of the time.")
    st.write("- **2019-2025, seven walk-forward years:** the best networks are 0.6-0.8% better than the random "
             "walk, about the size of the noise between training runs.")

c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Limitations")
    for x in content.LIMITATIONS:
        st.write(f"- {L.fill(x)}")
with c2:
    st.subheader("Next steps")
    for x in content.FUTURE_WORK:
        st.write(f"- {L.fill(x)}")

with st.expander("References"):
    for r in content.REFERENCES:
        st.write(f"- {r}")
st.caption(f"Code and data: {content.REPO_URL}")

theme.footer(KEY)
