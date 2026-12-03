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
    for r in m.itertuples():
        st.write(f"- **{int(r.horizon)} day{'s' if r.horizon > 1 else ''} ahead:** typical error "
                 f"${r.rmse_usd:.2f} per barrel (RMSE), direction right {r.dir_acc:.0%} of the time.")

c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Limitations")
    for x in content.LIMITATIONS:
        st.write(f"- {x}")
with c2:
    st.subheader("Next steps")
    for x in content.FUTURE_WORK:
        st.write(f"- {x}")

with st.expander("References"):
    for r in content.REFERENCES:
        st.write(f"- {r}")
st.caption(f"Code and data: {content.REPO_URL}")

theme.footer(KEY)
