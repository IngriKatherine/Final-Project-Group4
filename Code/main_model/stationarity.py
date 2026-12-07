"""
Stationarity check of the variable the model predicts: the WTI spot price (cfg data.target).

Two figures, three panels each (training / validation / test blocks shaded in the top panel)
  wti_stationarity.png         the price level: series over time, ACF, PACF
  wti_growth_stationarity.png  the daily log growth log(P[t] / P[t-1]) (data.inputs / target_transform
                               growth): series over time, ACF, PACF
Note under each figure: Augmented Dickey-Fuller test (H0: unit root, i.e. non-stationary) on the
price level and on the daily log growth.

Outputs (Code/results/stationarity/)
  wti_stationarity.png, wti_growth_stationarity.png, adf.csv

Usage (from Code/):
    python -m main_model.stationarity
    python -m main_model.stationarity --lags 60
"""
from __future__ import annotations

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller

from main_model.data import load_levels
from project import load_config, path


def adf(series: pd.Series, name: str) -> dict:
    """ADF with a constant, lag length chosen by AIC."""
    with warnings.catch_warnings():                  # statsmodels 0.15 return-type notice
        warnings.simplefilter("ignore", FutureWarning)
        stat, p, lags, n, crit, _ = adfuller(series.dropna(), regression="c", autolag="AIC")
    return {"series": name, "adf_stat": stat, "p_value": p, "lags": lags, "n": n,
            "crit_1%": crit["1%"], "crit_5%": crit["5%"], "crit_10%": crit["10%"],
            "stationary_5%": bool(p < 0.05)}


def describe(r: dict) -> str:
    verdict = "reject unit root -> stationary" if r["stationary_5%"] else "cannot reject unit root -> non-stationary"
    return (f"{r['series']}: ADF = {r['adf_stat']:.3f}, p = {r['p_value']:.4f} "
            f"(5% critical value {r['crit_5%']:.2f}, {r['lags']} lags, n = {r['n']})  =>  {verdict}")


def figure(cfg: dict, series: pd.Series, title: str, ylabel: str, short: str, suptitle: str, note: str,
           lags: int, file) -> None:
    """Series over time (validation / test shaded), its ACF and PACF, and the ADF note."""
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.35, wspace=0.2)
    ax_p, ax_acf, ax_pacf = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    ax_p.plot(series.index, series.values, lw=0.8 if series.min() > 0 else 0.5, color="#1f4e79")
    tr, va = pd.Timestamp(cfg["split"]["train_end"]), pd.Timestamp(cfg["split"]["val_end"])
    ax_p.axvspan(tr, va, color="#f2c14e", alpha=0.25, label="validation")
    ax_p.axvspan(va, series.index[-1], color="#d1495b", alpha=0.2, label="test")
    if series.min() < 0:
        ax_p.axhline(0, color="black", lw=0.6)
    ax_p.set_title(title)
    ax_p.set_ylabel(ylabel)
    ax_p.legend(loc="upper left", frameon=False)
    ax_p.grid(alpha=0.3)

    plot_acf(series, lags=lags, ax=ax_acf, title=f"ACF of {short}")
    plot_pacf(series, lags=lags, ax=ax_pacf, method="ywm", title=f"PACF of {short}")
    for a in (ax_acf, ax_pacf):
        a.set_xlabel("lag (trading days)")
        a.grid(alpha=0.3)
    if series.min() < 0:                             # returns: autocorrelations are small, zoom in
        for a in (ax_acf, ax_pacf):
            a.set_ylim(-0.25, 0.25)
            a.text(0.98, 0.95, "lag 0 (= 1) off scale", transform=a.transAxes, ha="right", va="top", fontsize=8)

    fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=9, family="monospace",
             bbox=dict(boxstyle="round", facecolor="#f4f4f4", edgecolor="#bbbbbb"))
    fig.suptitle(f"{suptitle} ({series.index[0].date()} to {series.index[-1].date()})", fontsize=13)
    fig.subplots_adjust(bottom=0.16, top=0.92)
    fig.savefig(file, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lags", type=int, default=40, help="lags shown in the ACF / PACF")
    args = ap.parse_args()

    cfg = load_config()
    target = cfg["data"]["target"]
    price = load_levels(cfg)[target].dropna()
    pos = price.where(price > 0)                     # WTI closed below zero on 2020-04-20
    log_ret = np.log(pos).diff().dropna()

    results = [adf(price, f"{target} price level"), adf(log_ret, f"{target} daily log growth")]

    note = "Augmented Dickey-Fuller test (H0: unit root)\n" + "\n".join(describe(r) for r in results)
    out = path(cfg, "results_dir", "stationarity")
    out.mkdir(parents=True, exist_ok=True)
    figure(cfg, price, f"{target} spot price over time", "USD per barrel", f"{target} price",
           "Stationarity check of the target in level", note, args.lags, out / "wti_stationarity.png")
    figure(cfg, log_ret, f"{target} daily log growth log(P[t] / P[t-1]) over time", "log growth",
           f"{target} log growth", "Stationarity check of the target in growth", note, args.lags,
           out / "wti_growth_stationarity.png")
    pd.DataFrame(results).to_csv(out / "adf.csv", index=False)

    print(note)
    print(f"saved {out / 'wti_stationarity.png'} and {out / 'wti_growth_stationarity.png'}")


if __name__ == "__main__":
    main()
