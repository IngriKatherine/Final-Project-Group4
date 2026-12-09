"""Backup: the references of the final report, read from Final-Group-Report.md section 7 (so an edit to the report
shows up here), plus the sources of the nowcasting examples on slide 1."""
import streamlit as st

import content
import loaders as L
import theme

KEY = "A4_references"
theme.header(KEY)

refs, notes = L.report_references()
if not refs:
    st.warning("Section 7 of Final-Group-Project-Report/Final-Group-Report.md was not found.", icon=":material/warning:")
else:
    st.subheader("Final report, section 7")
    st.markdown("\n".join(f"{i}. {r}" for i, r in enumerate(refs, 1)))
    if notes:
        st.markdown(notes)

st.subheader("Nowcasting examples (slide 1)")
st.markdown("\n".join(f"- {r}" for r in content.NOWCASTING_REFS))
st.caption("The presentation app follows the course's Streamlit examples (Data-Visualization/streamlit, A. Jafari).")

theme.footer(KEY)
