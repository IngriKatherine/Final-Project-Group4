"""Oil fundamentals and adaptive forecast combination (exploratory; see README_hybrid.md).

Timing of the fundamentals (row t = information known at WTI settlement on trading day t)
-------------------------------------------------------------------------------------------
* Brent, NY Harbor heating oil and gasoline, OVX: daily closes that may be taken after WTI
  settlement (OVX closes 16:15 ET; Brent is a London assessment). Every one of them is lagged by
  one trading row, so row t uses the value of day t-1.
* EIA weekly commercial crude stocks (WCESTUS1), week ending Friday W, are released on the
  following Wednesday at 10:30 ET (Thursday or later in holiday weeks). The value for W is
  attached to calendar day W + 6 (Thursday), then lagged one trading row like the rest, so it
  first reaches the row of Friday W + 7 or later. This survives a release delay of two days.
* inv_gap compares the log stock level with the mean of the same ISO week in the previous
  5 years, using past weeks only.

Combination (forecasts of the h-step log return)
------------------------------------------------
At origin t only forecasts whose target date is <= t are scored (their outcome is known at t).
* cls_rw      : min ||y - F w||^2  s.t.  w >= 0, sum(w) <= 1  over the last `window` of them.
                The random walk forecasts a zero return, so 1 - sum(w) is its weight and the
                combination shrinks to the random walk when no member has helped.
* inverse_mse : weight proportional to 1 / MSE over the same window, random walk included.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cra_data import asof_on_calendar
from .utils import CODE_DIR, path

GAL_PER_BBL = 42.0


# -----------------------------------------------------------------------------
# Fundamentals
# -----------------------------------------------------------------------------
def load_inventories(cfg: dict) -> pd.Series:
    df = pd.read_excel(path(cfg, "raw_dir", "WCESTUS1w.xls"), sheet_name=1, skiprows=2)
    s = pd.Series(df.iloc[:, 1].astype(float).values, index=pd.to_datetime(df.iloc[:, 0]), name="stocks")
    return s.dropna().sort_index()


def load_gasoline(cfg: dict) -> pd.Series:
    df = pd.read_csv(path(cfg, "raw_dir", "DGASNYH.csv"), index_col=0, parse_dates=True)
    return pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().rename("GAS")


def inventory_features(stocks: pd.Series, season_years: int) -> pd.DataFrame:
    """Weekly inv_chg4 and inv_gap, indexed by week-ending date (no publication lag yet)."""
    ls = np.log(stocks)
    week = stocks.index.isocalendar().week.values.astype(int)
    year = stocks.index.year.values
    gap = np.full(len(ls), np.nan)
    for i in range(len(ls)):
        past = (week == week[i]) & (year < year[i]) & (year >= year[i] - season_years)
        if past.sum() == season_years:
            gap[i] = ls.iloc[i] - ls.values[past].mean()
    return pd.DataFrame({"inv_chg4": ls.diff(4).values, "inv_gap": gap}, index=stocks.index)


def build_fundamentals(cfg: dict, lv: pd.DataFrame, stocks: pd.Series | None = None,
                       gas: pd.Series | None = None) -> pd.DataFrame:
    """Unscaled fundamentals on the WTI calendar of `lv` (levels.csv), every column usable at row t."""
    f = cfg["fundamentals"]
    stocks = load_inventories(cfg) if stocks is None else stocks
    gas = load_gasoline(cfg) if gas is None else gas
    cal, lag, stale = lv.index, f["market_lag_rows"], f["staleness_rows"]

    lw = np.log(lv["WTI"])
    gas_c = asof_on_calendar(gas, cal, stale)
    same_day = pd.DataFrame({
        "brent_wti": np.log(lv["BRENT"]) - lw,
        "crack_ho": np.log(GAL_PER_BBL * lv["HEATOIL"]) - lw,
        "crack_gas": np.log(GAL_PER_BBL * gas_c) - lw,
        "log_ovx": np.log(lv["OVX"]),
    }, index=cal)

    inv = inventory_features(stocks, f["inventory_season_years"])
    inv.index = inv.index + pd.Timedelta(days=f["inventory_usable_after_days"])
    inv_c = pd.DataFrame({c: asof_on_calendar(inv[c].dropna(), cal, stale) for c in inv.columns}, index=cal)

    out = pd.concat([same_day, inv_c], axis=1).shift(lag)     # everything from day t-1 or earlier
    out.insert(0, "r_wti", lw.diff())
    return out[f["features"]]


# -----------------------------------------------------------------------------
# Combination
# -----------------------------------------------------------------------------
def cls_rw_weights(y: np.ndarray, F: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Exact solution by enumerating supports (k <= 6 members: 63 supports x 2 cases).

    For every support S: (a) least squares on S; (b) least squares on S with sum(w) = 1.
    Keep feasible candidates (w >= 0, sum <= 1) and return the one with the smallest loss;
    w = 0 (pure random walk) is always a candidate. The convex problem's optimum is among them.
    """
    k = F.shape[1]
    s = np.sqrt((F ** 2).mean()) or 1.0                  # rescale: forecasts are ~1e-3
    Fs, ys = F / s, y / s
    A, b = Fs.T @ Fs, Fs.T @ ys
    loss = lambda w: w @ A @ w - 2 * b @ w
    best_w, best = np.zeros(k), 0.0
    for mask in range(1, 2 ** k):
        S = [j for j in range(k) if mask >> j & 1]
        As, bs = A[np.ix_(S, S)], b[S]
        Ai = np.linalg.pinv(As)
        cands = [Ai @ bs]
        one = np.ones(len(S))
        den = one @ Ai @ one
        if den > tol:                                    # sum(w) = 1: w = Ai (b - mu 1)
            mu = (one @ Ai @ bs - 1.0) / den
            cands.append(Ai @ (bs - mu * one))
        for ws in cands:
            if (ws >= -1e-12).all() and ws.sum() <= 1 + 1e-9:
                w = np.zeros(k)
                w[S] = np.clip(ws, 0, None)
                if (v := loss(w)) < best - 1e-15:
                    best, best_w = v, w
    return best_w


def inverse_mse_weights(y: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Weights of the members; the random walk (forecast 0) gets 1 - sum."""
    mse = np.concatenate([((y[:, None] - F) ** 2).mean(0), [(y ** 2).mean()]])
    w = (1 / mse) / (1 / mse).sum()
    return w[:-1]


WEIGHTS = {"cls_rw": cls_rw_weights, "inverse_mse": inverse_mse_weights}


def combine(origin: pd.DatetimeIndex, target: pd.DatetimeIndex, y: np.ndarray, F: np.ndarray,
            eval_mask: np.ndarray, method: str, window: int, min_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """Real-time combined forecast at every origin in eval_mask.

    Rows must be sorted by origin. Returns (combined forecast, member weights) for those rows.
    """
    order = np.argsort(target.values, kind="stable")
    fit = WEIGHTS[method]
    preds, weights = [], []
    for i in np.flatnonzero(eval_mask):
        known = order[target.values[order] <= origin[i]]           # outcomes known at origin i
        known = known[origin.values[known] < origin[i]][-window:]   # the most recent `window`
        if len(known) < min_obs:
            raise ValueError(f"only {len(known)} realised forecasts before {origin[i].date()}")
        w = fit(y[known], F[known])
        weights.append(w)
        preds.append(F[i] @ w)
    return np.array(preds), np.array(weights)
