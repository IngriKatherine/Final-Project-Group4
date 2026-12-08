"""Conclusions: the result, limitations, next steps, references."""
import streamlit as st

import content
import loaders as L
import theme

KEY = "10_conclusions"
theme.header(KEY)

m = L.test_metrics()
if m is not None:
    st.subheader("The forecast in one line per horizon")
    rw = L.random_walk_rmse(list(m.horizon)) or [None] * len(m)
    for r, b in zip(m.itertuples(), rw):
        vs = (f", {'below' if r.rmse_usd < b else 'above'} the random walk's ${b:.2f} ({r.rmse_usd / b - 1:+.1%})"
              if b else "")
        st.write(f"- **{int(r.horizon)} day{'s' if r.horizon > 1 else ''} ahead:** typical error "
                 f"${r.rmse_usd:.2f} per barrel (RMSE){vs}; direction right {r.dir_acc:.0%} of the time.")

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
