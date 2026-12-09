"""Annex (backup for questions): every input and architecture comparison against the random walk.

Reads the comparison runs of main_model/input_ablation.py (Code/results/input_ablation*/metrics.csv), so a rerun
updates the tables. Values are R² against the random walk in %: 1 - RMSE² / RMSE_RW², positive = better.
"""
import pandas as pd
import streamlit as st

import loaders as L
import theme

KEY = "A2_comparisons"
theme.header(KEY)

COLS = [f"{s} {h}d" for s in ("val", "test") for h in (1, 5, 20)]


def r2_table(runs: list[tuple[str, str]], versions: list[str] | None = None) -> pd.DataFrame | None:
    """One row per (run, version): R² against the random walk in %, validation and test, 1 / 5 / 20 days."""
    rows = []
    for label, folder in runs:
        m = L._csv(L.RESULTS / folder / "metrics.csv")
        if m is None:
            continue
        m = m[m.model != "Random walk"]
        for version, g in m.groupby("model", sort=False):
            if versions and version not in versions:
                continue
            r = {"run": label, "version": version}
            for s in ("val", "test"):
                for x in g[g.split == s].itertuples():
                    r[f"{s} {int(x.horizon)}d"] = 100 * x.R2_oos_vs_RW
            rows.append(r)
    if not rows:
        return None
    return pd.DataFrame(rows).set_index(["run", "version"]).reindex(columns=COLS)


def show(df: pd.DataFrame | None, note: str, command: str):
    if df is None:
        theme.pending("These comparison results are not in Code/results yet.", command)
        return
    sty = (df.style.format("{:+.1f}", na_rep="-")
           .map(lambda v: f"color: {'#0B5E36' if v > 0 else '#8E1F17'}" if pd.notna(v) and v != 0 else ""))
    st.dataframe(sty, width="stretch")
    st.caption(note)


tab_main, tab_deep, tab_designs = st.tabs(["Inputs and long memory", "Deeper + interactions",
                                           "Other validation designs"])

with tab_main:
    show(r2_table([("DTDNN, supply as levels", "input_ablation_tdnn_supplylevel"),
                   ("DTDNN, supply as growth", "input_ablation_tdnn"),
                   ("LSTM, supply as levels", "input_ablation_supplylevel"),
                   ("LSTM, supply as growth", "input_ablation")]),
         "Train to 2024, validate 2025, test 2026. Base = market inputs + WTI only; + satellite = AIS and the image "
         "series; + AIS only = ship tracking alone; + chart = the CNN branch. The best model is the DTDNN with the "
         "satellite inputs as levels, chosen on validation.",
         "python -u -m main_model.input_ablation --long-memory tdnn --supply level --variants base sat ais")

with tab_deep:
    show(r2_table([("DTDNN, deeper + interactions", "input_ablation_tdnn_deep_iboth"),
                   ("LSTM, deeper + interactions", "input_ablation_deep_iboth")]),
         "Deeper networks (more layers in every branch) with interaction features and an interaction layer, "
         "definitions from main_model/arch_experiments.py. About twice the weights, no gain on 2026.",
         "python -u -m main_model.run_comparisons --setups main_lstm main_tdnn --deep --interactions both")

with tab_designs:
    show(r2_table([("DTDNN, validate 2022-2025", "input_ablation_tdnn_train2021"),
                   ("LSTM, validate 2022-2025", "input_ablation_train2021"),
                   ("DTDNN, rolling fold: test 2025", "input_ablation_tdnn_y2025"),
                   ("LSTM, rolling fold: test 2025", "input_ablation_y2025")]),
         "Run on the model before the input cap and the growth inputs (supply as levels). Compare the 'val 20d' "
         "column with the first tab: validating on four years instead of 2025 alone shrinks the DTDNN's 20-day "
         "validation gain. In the 2025 fold the test year is 2025 itself.",
         "python -u -m main_model.run_comparisons --setups multi_lstm multi_tdnn fold2025_lstm fold2025_tdnn")

st.subheader("What the comparisons say")
st.markdown(
    "- **Validation gains rarely survive 2026.** The time-delay network looks strong on 2025 at 20 days and loses "
    "to the random walk there on 2026 in every setup.\n"
    "- **Satellite inputs work better as levels.** As a growth, the 2026 closure is one capped day; as a level, "
    "it stays visible for months.\n"
    "- **AIS alone breaks down in the closure.** In 2026 it falls far below anything in training. Adding the image "
    "series keeps the network more stable, but they add little beyond AIS on validation, and week by week the "
    "satellite flow is uncorrelated with AIS (slide 6), so this is not evidence that it sees dark tankers.\n"
    "- **More capacity does not help.** Deeper networks with interactions doubled the weights without a gain.\n"
    "- **The chart never helps** (slide 7).\n"
    "- **No difference against the random walk is statistically significant after correcting for the number of "
    "comparisons** (Diebold-Mariano and Clark-West tests with Holm correction, in each run's summary.md).")

theme.footer(KEY)
