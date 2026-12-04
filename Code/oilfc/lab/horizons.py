"""Research extension: predictability of WTI by horizon (5, 21, 63 trading days) and evaluation frequency.

The original task (1, 5, 20 trading days) is unchanged. Here horizons are 5, 21 and 63 trading days (about a week,
a month, three months). Every model is refitted annually exactly as in the lab protocol (targets up to the end of
Y-2, tuning on Y-1, 8-year window for ridge) on all daily origins; forecasts are then evaluated at daily, weekly
(last trading day of the week) and monthly (last trading day of the month) origins. Errors are on h-day log returns,
so horizons are comparable (R2_OS = 1 - MSE / MSE_RW). Clark-West p values use HAC variances with lags equal to the
number of overlapping origins (ceil(h / spacing) - 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..metrics import clark_west
from .models import arma_forecasts, fit_tabular
from .protocol import _rows, years_bounds

HORIZONS = (5, 21, 63)
FUT = {5: ["basis_spot"], 21: ["basis_spot", "slope12"], 63: ["basis_spot", "slope14"]}   # maturity-matched futures
CURVE = ["basis_spot", "slope12", "slope14"]


def _targets(store, h):
    lp = np.log(store["WTI"])
    t = {"y": (lp.shift(-h) - lp).values, "tdate": pd.Series(store.index, index=store.index).shift(-h).values,
         "ok": np.ones(len(store), bool)}
    bad = store["interp"].values == 1                       # drop windows touching the interpolated 2020-04-20 print
    near = pd.Series(bad).rolling(h + 1, min_periods=1).max().shift(-h).fillna(0).values.astype(bool) | bad
    t["ok"] = ~near
    return t


def forecasts(store, years, train_start="1986-01-01") -> pd.DataFrame:
    start, out = pd.Timestamp(train_start), []
    r = store["r1"].values
    for h in HORIZONS:
        tg = {h: _targets(store, h)}
        X = store[CURVE].values
        ok = ~np.isnan(X).any(1)
        for Y in years:
            tr, va, ev = _rows(store, tg, h, ok, Y, start, 8)
            ev &= tg[h]["ok"]
            if ev.sum() == 0:
                continue
            y = tg[h]["y"]
            f, _ = fit_tabular("ridge", X[tr], y[tr], X[va], y[va], {"zero_mean": True})
            fit = (store.index >= start) & (store.index <= years_bounds(Y)[0])
            arma = arma_forecasts(r, fit, [h])[:, 0]
            futs = store[FUT[h]].sum(axis=1, min_count=len(FUT[h])).values      # log(F_maturity / S)
            i = np.flatnonzero(ev)
            out.append(pd.DataFrame({"h": h, "year": Y, "origin": store.index[i], "y": y[i], "rw": 0.0,
                                     "arima": arma[i], "futures": futs[i], "ridge_curve": f(X[i])}))
    return pd.concat(out, ignore_index=True)


def evaluate(fc: pd.DataFrame, periods: dict) -> pd.DataFrame:
    o = pd.DatetimeIndex(fc["origin"])
    sampling = {"daily": np.ones(len(fc), bool),
                "weekly": (pd.Series(o).groupby(o.to_period("W")).transform("max") == o).values,
                "monthly": (pd.Series(o).groupby(o.to_period("M")).transform("max") == o).values}
    space = {"daily": 1, "weekly": 5, "monthly": 21}
    rows = []
    for (h,), g in fc.groupby(["h"]):
        for sname, smask in sampling.items():
            gs = g[smask[g.index]]
            for pname, (a, b) in periods.items():
                d = gs[(gs.year >= a) & (gs.year <= b)]
                for m in ("arima", "futures", "ridge_curve"):
                    dd = d.dropna(subset=[m])
                    e2, e2rw = (dd.y - dd[m]) ** 2, dd.y ** 2
                    lags = int(np.ceil(h / space[sname]))
                    cw = clark_west(dd.y.values, np.zeros(len(dd)), dd[m].values, h=lags)
                    rows.append({"h": h, "sampling": sname, "period": pname, "model": m, "n": len(dd),
                                 "R2_OS": 1 - e2.sum() / e2rw.sum(), "rmse_gain": 1 - np.sqrt(e2.mean() / e2rw.mean()),
                                 "mae_gain": 1 - (dd.y - dd[m]).abs().mean() / dd.y.abs().mean(),
                                 "DirAcc": float(np.mean(np.sign(dd.y) == np.sign(dd[m]))), "CW_p": cw["CW_p_value"]})
    return pd.DataFrame(rows)
