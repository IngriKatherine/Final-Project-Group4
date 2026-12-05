"""
Inputs and targets for the futures-basis models, on the main model's calendar and split.

  basis(t) = log F(t - 1) - log S(t - 1)
      F: WTI front-month futures close (Yahoo CL=F, Data/YAHOO/ohlcv_WTI.csv, already downloaded for the charts)
      S: WTI spot (Data/processed/levels.csv, the main model's target series)
  The futures price enters with a one-day lag (futures_basis.futures_lag_days), so row t only uses
  information available at the close of day t.

Targets follow main_model/data.py exactly: log(P[t+h] / P[t]) by forecast origin, train / val / test
by origin date, and a target that falls in a later block is masked (NaN).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from main_model.data import SPLITS, _block, load_levels
from project import path


def load_futures(cfg: dict) -> pd.Series:
    f = path(cfg, "yahoo_dir", "ohlcv_WTI.csv")
    if not f.exists():
        raise SystemExit(f"{f} not found - run data_collection.fetch_market_data first")
    close = pd.read_csv(f, index_col=0, parse_dates=True)["Close"].sort_index()
    return close.where(close > 0)                     # CL=F settled at -37.63 on 2020-04-20


def build_frame(levels: pd.DataFrame, futures: pd.Series, cfg: dict) -> pd.DataFrame:
    """One row per business day of `levels`: spot, daily log return, basis and its 5-day mean.
    Every column at row t depends only on data dated <= t (tests/test_futures_basis.py)."""
    target, fb = cfg["data"]["target"], cfg["futures_basis"]
    idx = levels.index
    fut = futures.reindex(idx.union(futures.index)).ffill(limit=5).reindex(idx)
    lp = np.log(levels[target])
    basis = (np.log(fut) - lp).shift(fb["futures_lag_days"])
    out = pd.DataFrame({target: levels[target], "r1": lp.diff(), "basis": basis,
                        "basis_ma5": basis.rolling(5, min_periods=3).mean()}, index=idx)
    return out.iloc[1:]                               # as main_model.data: the first return is undefined


def load_frame(cfg: dict) -> pd.DataFrame:
    return build_frame(load_levels(cfg), load_futures(cfg), cfg)


@dataclass
class Targets:
    dates: pd.DatetimeIndex
    price: np.ndarray           # (T,)      WTI at the origin
    y: np.ndarray               # (T, n_h)  h-day log return, NaN = unknown or crosses a split boundary
    true_price: np.ndarray      # (T, n_h)
    target_dates: np.ndarray    # (T, n_h)
    block: np.ndarray           # (T,)      0 train, 1 val, 2 test (by origin date)
    horizons: list

    def rows(self, split: str, j: int | None = None) -> np.ndarray:
        """Origins of a split; with a horizon index j, only those whose target exists."""
        m = self.block == SPLITS.index(split)
        if j is not None:
            m &= ~np.isnan(self.y[:, j])
        return np.flatnonzero(m)


def make_targets(frame: pd.DataFrame, cfg: dict) -> Targets:
    dates, horizons = frame.index, cfg["model"]["horizons"]
    p = frame[cfg["data"]["target"]].to_numpy(float)
    block = _block(dates, cfg)
    T = len(p)
    y = np.full((T, len(horizons)), np.nan)
    true_price = np.full_like(y, np.nan)
    target_dates = np.full(y.shape, np.datetime64("NaT", "ns"))
    for j, h in enumerate(horizons):
        y[:-h, j] = np.log(p[h:] / p[:-h])
        true_price[:-h, j] = p[h:]
        target_dates[:-h, j] = dates.values[h:]
        crosses = np.zeros(T, bool)
        crosses[:-h] = _block(pd.DatetimeIndex(dates.values[h:]), cfg) != block[:-h]
        y[crosses, j] = np.nan
    return Targets(dates, p, y, true_price, target_dates, block, horizons)
