"""
Figures for the individual report, drawn from the saved results in ../../Code/results/ (no training).

Usage (from this folder):  python make_figures.py
Needs: pandas, numpy, matplotlib. Output: figures/fig*.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).parent
RES = HERE.parent.parent / "Code" / "results"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})
C = {"k3v_scaled": "#1f6f8b", "heston": "#d1495b", "free": "#edae49", "har": "#66a182",
     "garch": "#8d6a9f", "naive": "#999999"}
NAME = {"k3v_scaled": "K3v curve model", "heston": "Neural Heston", "free": "Network, free heads",
        "har": "HAR-RV", "garch": "GARCH(1,1)", "naive": "Naive 22-day"}


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(-0.15, 10.2), ax.set_ylim(0, 4), ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=0.9, color="#333"))

    box(0.0, 2.7, 1.9, 1.0, "WTI futures curve\nEIA CL1-4 + Yahoo\ndeferred (2000-2026)", "#e8eef3")
    box(2.4, 2.7, 2.2, 1.0, "K3v state space\n3 factors + 2 regimes\nKim filter, refit yearly", "#cfe3ec")
    box(5.2, 3.05, 2.2, 0.75, "Filtered states\nchi_f, chi_s, p_stress, d xi", "#e8eef3")
    box(5.2, 2.05, 2.2, 0.75, "Closed-form variance\nforecast (test A)", "#e8eef3")
    box(7.9, 3.05, 2.1, 0.75, "Test B: extra inputs\nto main model (price)", "#f6e3c6")
    box(7.9, 2.05, 2.1, 0.75, "QLIKE vs HAR,\nGARCH, networks", "#f6e3c6")
    arrow(1.9, 3.2, 2.4, 3.2), arrow(4.6, 3.3, 5.2, 3.4), arrow(4.6, 3.0, 5.2, 2.45)
    arrow(7.4, 3.42, 7.9, 3.42), arrow(7.4, 2.42, 7.9, 2.42)

    box(0.0, 0.2, 1.9, 1.0, "Main model encoder\nDTDNN (250 d) +\nLSTM (20 d)", "#e8eef3")
    box(2.4, 0.2, 2.2, 1.0, "3 outputs z\n-> softplus ->\nv0, theta, kappa", "#f3d3d8")
    box(5.2, 0.2, 2.2, 1.0, "Heston term structure\nE[RV(h)], h = 1, 5, 20", "#f3d3d8")
    box(7.9, 0.2, 2.1, 1.0, "QLIKE loss vs\nrealised variance", "#f6e3c6")
    arrow(1.9, 0.7, 2.4, 0.7), arrow(4.6, 0.7, 5.2, 0.7), arrow(7.4, 0.7, 7.9, 0.7)
    ax.text(0, 3.9, "(a) Futures-curve model", fontsize=8.5, weight="bold")
    ax.text(0, 1.4, "(b) Neural Heston output layer", fontsize=8.5, weight="bold")
    fig.savefig(OUT / "fig1_pipeline.png")


def fig_states():
    s = pd.read_csv(RES / "curve_rolling" / "states_K3v_fit2024.csv", index_col=0, parse_dates=True)
    spot = np.exp(s.chi_f + s.chi_s + s.xi)
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 6.2), sharex=True)
    ax[0].plot(spot.index, spot, color="#333", lw=0.8)
    ax[0].plot(spot.index, np.exp(s.xi), color=C["k3v_scaled"], lw=1.0)
    ax[0].set_ylabel("USD/bbl"), ax[0].legend(["model spot exp(chi_f+chi_s+xi)", "equilibrium exp(xi)"],
                                              frameon=False, fontsize=7, loc="upper left")
    ax[1].plot(s.index, s.chi_f, color=C["heston"], lw=0.7), ax[1].set_ylabel("chi_f (fast)")
    ax[2].plot(s.index, s.chi_s, color=C["free"], lw=0.9), ax[2].set_ylabel("chi_s (slow)")
    ax[3].fill_between(s.index, s.p_stress, color=C["garch"], alpha=0.6, lw=0)
    ax[3].set_ylabel("P(stressed)"), ax[3].set_ylim(0, 1)
    for a in ax[1:3]:
        a.axhline(0, color="#999", lw=0.5)
    fig.align_ylabels(ax)
    fig.savefig(OUT / "fig2_states.png")


def fig_vol_by_year():
    b = pd.read_csv(RES / "vol_test" / "by_year.csv")
    b = b[b.horizon == 20]
    keys = ["k3v_scaled", "har", "garch", "heston", "free"]
    x = np.arange(len(b))
    w = 0.16
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for i, k in enumerate(keys):
        ax.bar(x + (i - 2) * w, b[f"QLIKE {k}"], w, color=C[k], label=NAME[k])
    ax.set_xticks(x, [str(p).replace(" (seen)", "\n(seen)") for p in b.period])
    ax.set_yscale("log"), ax.set_ylabel("QLIKE, 20 days (log scale)")
    ax.legend(frameon=False, ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(OUT / "fig3_vol_by_year.png")


def fig_heston():
    p = pd.read_csv(RES / "heston_experiments" / "pooled.csv")
    keys = ["free", "heston", "naive", "har", "garch"]
    hs = [1, 5, 20]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for a, h in zip(ax, hs):
        q = p[p.horizon == h].set_index("key").QLIKE
        a.bar(range(len(keys)), [q[k] for k in keys], color=[C[k] for k in keys])
        a.set_xticks(range(len(keys)), ["free", "Heston", "naive", "HAR", "GARCH"], rotation=35, fontsize=7)
        a.set_title(f"h = {h}", fontsize=9)
    ax[0].set_ylabel("QLIKE, pooled 2019-2025")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_heston.png")


def fig_kalman_check():
    k = pd.read_csv(RES / "kalman_check.csv")
    years = [str(y) for y in range(2019, 2026)]
    bases = list(dict.fromkeys(k.base))
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    cols = ["#1f6f8b", "#edae49", "#66a182"]
    for a, h in zip(ax, [1, 5, 20]):
        x = np.arange(len(years))
        for i, (bname, c) in enumerate(zip(bases, cols)):
            r = k[(k.base == bname) & (k.horizon == h)].iloc[0]
            a.bar(x + (i - 1) * 0.27, [r[y] for y in years], 0.27, color=c, label=bname)
        a.axhline(0, color="#333", lw=0.6)
        a.set_xticks(x, [y[2:] for y in years]), a.set_title(f"h = {h}", fontsize=9)
    ax[0].set_ylabel("RMSE change with curve states, %\n(> 0 = worse)")
    ax[1].legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.savefig(OUT / "fig5_kalman_check.png")


if __name__ == "__main__":
    fig_pipeline(), fig_states(), fig_vol_by_year(), fig_heston(), fig_kalman_check()
    print("figures written to", OUT)
