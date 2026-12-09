"""Slide 8, What else we tried, and what we learned: the experiments table, the conclusions, limitations and
references."""
import streamlit as st

import content
import loaders as L
import theme

KEY = "08_lessons"
theme.header(KEY)

TRIED = [
    ("Price levels instead of growth", L.fill("{levels_val} worse on validation")),
    ("LSTM long memory instead of TDNN", "Worse at 20 days, twice the weights"),
    ("Chart CNN branch", L.fill("No gain, {chart_extra} extra weights")),
    ("Geopolitical Risk index, Google Trends", "Helped on 2025, not on 2026"),
    ("LSTM + TDNN average", "Beat the random walk on 2026 (8.62 vs 8.74)"),
    ("Gamma memory, NARX error feedback", "Built; still being tuned"),
]

left, right = st.columns([1.1, 1], gap="large")
with left:
    rows = "".join(f'<tr style="border-bottom:1px solid {theme.RULE}"><td style="padding:0.45rem 0.4rem">{a}</td>'
                   f"<td>{b}</td></tr>" for a, b in TRIED)
    st.html(f"""
    <table style="width:100%; border-collapse:collapse; font-size:1rem">
      <thead><tr style="text-align:left; border-bottom:2px solid {theme.INK}">
        <th style="padding:0.4rem">Tried</th><th>Result</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>""")
    if "A2_comparisons" in theme.PAGES:
        st.page_link(theme.PAGES["A2_comparisons"], label="Backup: every comparison", icon=":material/table_chart:")

with right:
    st.subheader("Conclusions")
    st.markdown(
        "1. **Satellite images can measure oil supply daily**, months before official data.\n"
        "2. **The TDNN is the strongest architecture** for long market memory.\n"
        "3. **One validation year can mislead;** rolling windows and significance tests are what make results "
        "trustworthy.\n"
        "4. **Next step:** a longer satellite history, so the supply signal can be learned across many shocks, "
        "not just one.")

theme.callout("Thank you. Questions?")

c1, c2 = st.columns(2)
with c1, st.expander("Limitations"):
    for x in content.LIMITATIONS:
        st.write(f"- {L.fill(x)}")
with c2, st.expander("References"):
    refs, notes = L.report_references()
    st.markdown("\n".join(f"{i}. {r}" for i, r in enumerate(refs, 1)) or "Report references not found.")
    if notes:
        st.markdown(notes)
    st.markdown("**Nowcasting examples (slide 1)**\n\n" + "\n".join(f"- {r}" for r in content.NOWCASTING_REFS))
    if "A4_references" in theme.PAGES:
        st.page_link(theme.PAGES["A4_references"], label="All references on one page", icon=":material/menu_book:")
st.caption(f"Code and data: {content.REPO_URL}")

theme.footer(KEY)
