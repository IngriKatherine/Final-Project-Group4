"""
Inputs and targets of the main model.

Conventions
  * Row t holds what is known at the close of day t (the forecast origin).
  * Target for horizon h: the log return log(P[t+h] / P[t]) of WTI, one column per horizon.
  * A sample belongs to train / val / test by its ORIGIN date. A target whose date falls in a
    later block is masked (NaN), so no training target lies in validation or test.
  * Means and standard deviations come from training rows only and are saved with the model,
    so test.py scales the data exactly as train.py did.

Three inputs per origin t
  x_long   (long_lookback, n_long)    WTI + FRED/Yahoo drivers, as log returns (differences for rates)
  x_short  (short_lookback, n_short)  WTI log return + Hormuz supply levels from the satellite images
  chart    (H, W)                     the latest WTI chart image (ending at most max_stale_days before t)

Optional (model.short_memory.ohlcv_features: true): four daily numbers from WTI futures OHLCV, the
information a chart is drawn from, added to x_short:
  OHLC_RANGE      (high - low) / close              intraday volatility
  OHLC_CLOSE_LOC  (close - low) / (high - low)      where the close sits in the day's range
  OHLC_GAP        log(open / previous close)        overnight gap
  OHLC_VOL_CHG    log(volume / 20-day mean volume)  unusual trading activity
Values that cannot be computed (non-positive prices in April 2020, missing volume) are set to the
training mean, and standardised values are clipped to +-5.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from project import load_config, path

RATE_COLUMNS = {"UST10Y", "UST2Y", "FEDFUNDS", "BREAKEVEN10Y"}         # can be <= 0: use differences
SUPPLY_COLUMNS = ["HZ_SAT_FLOW_MBD", "HZ_SAT_ANCHOR_MBBL", "HZ_SAT_LARGE_N", "HZ_OBS_AGE_D", "HZ_AIS_FLOW_MBD"]
AVAILABLE_FLAG = "HZ_SAT_AVAILABLE"
SPLITS = ("train", "val", "test")
OHLCV_COLUMNS = ["OHLC_RANGE", "OHLC_CLOSE_LOC", "OHLC_GAP", "OHLC_VOL_CHG"]


@dataclass
class Prepared:
    dates: pd.DatetimeIndex
    x_long: np.ndarray          # (T, n_long)   standardised
    x_short: np.ndarray         # (T, n_short)  standardised
    chart_idx: np.ndarray       # (T,)          row in `images`, -1 if no chart
    images: np.ndarray          # (N, H, W)     uint8
    y: np.ndarray               # (T, n_h)      standardised log returns, NaN = unknown / masked
    price: np.ndarray           # (T,)          WTI at the origin
    true_price: np.ndarray      # (T, n_h)      WTI at t + h
    target_dates: np.ndarray    # (T, n_h)
    splits: dict                # name -> origin row indices
    stats: dict                 # scaling statistics (saved in the checkpoint)
    long_cols: list
    short_cols: list
    horizons: list

    def returns(self, y_scaled: np.ndarray) -> np.ndarray:
        """Standardised model outputs -> log returns."""
        return y_scaled * self.stats["y_std"] + self.stats["y_mean"]


def load_levels(cfg: dict) -> pd.DataFrame:
    f = path(cfg, "processed_dir", "levels.csv")
    if not f.exists():
        raise SystemExit(f"{f} not found - run data_collection.build_dataset first")
    return pd.read_csv(f, index_col=0, parse_dates=True).sort_index()


def load_charts(cfg: dict) -> tuple[np.ndarray, pd.DatetimeIndex]:
    f = path(cfg, "charts_dir", "wti_charts.npz")
    if not f.exists():
        raise SystemExit(f"{f} not found - run data_collection.build_charts first")
    z = np.load(f, allow_pickle=False)
    return z["images"], pd.DatetimeIndex(z["dates"].astype("datetime64[ns]"))


def ohlcv_features(cfg: dict, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """The four OHLCV features on the levels calendar (latest futures day at most max_stale_days old)."""
    from input_models.charts.imaging import clean_ohlcv

    o = clean_ohlcv(pd.read_csv(path(cfg, "yahoo_dir", "ohlcv_WTI.csv"), index_col=0, parse_dates=True), verbose=False)
    pos = (o[["Open", "High", "Low", "Close"]] > 0).all(axis=1) & (o["Close"].shift(1) > 0)
    rng = o["High"] - o["Low"]
    f = pd.DataFrame({
        "OHLC_RANGE": (rng / o["Close"]).where(pos),
        "OHLC_CLOSE_LOC": ((o["Close"] - o["Low"]) / rng.where(rng > 0)).fillna(0.5),
        "OHLC_GAP": np.log(o["Open"] / o["Close"].shift(1)).where(pos),
        "OHLC_VOL_CHG": np.log(o["Volume"] / o["Volume"].rolling(20, min_periods=5).mean()),
    }, index=o.index).replace([np.inf, -np.inf], np.nan)
    m = pd.merge_asof(pd.DataFrame({"d": dates.astype("datetime64[ns]")}),
                      f.reset_index().rename(columns={f.index.name or "index": "d"}).astype({"d": "datetime64[ns]"}),
                      on="d", direction="backward", tolerance=pd.Timedelta(days=cfg["charts"]["max_stale_days"]))
    return m.set_index(dates)[OHLCV_COLUMNS]


def _block(dates: pd.DatetimeIndex, cfg: dict) -> np.ndarray:
    tr, va = pd.Timestamp(cfg["split"]["train_end"]), pd.Timestamp(cfg["split"]["val_end"])
    return np.select([dates <= tr, dates <= va], [0, 1], 2)


def _standardise(x: pd.DataFrame, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sub = x.to_numpy(float)[rows]
    mean, std = np.nanmean(sub, axis=0), np.nanstd(sub, axis=0)
    return mean, np.where(std > 1e-8, std, 1.0)


def prepare(cfg: dict, stats: dict | None = None) -> Prepared:
    target = cfg["data"]["target"]
    horizons = cfg["model"]["horizons"]
    levels = load_levels(cfg)
    market_cols = [c for c in list(cfg["data"]["fred_series"]) + list(cfg["data"]["yahoo_tickers"])]
    market_cols = [target] + [c for c in market_cols if c != target]

    # --- features --------------------------------------------------------------------------
    long = pd.DataFrame({c: levels[c].diff() if c in RATE_COLUMNS else np.log(levels[c]).diff()
                         for c in market_cols}, index=levels.index)
    short = pd.concat([long[[target]].add_suffix("_RET"), levels[SUPPLY_COLUMNS + [AVAILABLE_FLAG]]], axis=1)
    use_ohlcv = cfg["model"]["short_memory"].get("ohlcv_features", False)
    if use_ohlcv:
        short = pd.concat([short, ohlcv_features(cfg, levels.index)], axis=1)
    long, short, levels = long.iloc[1:], short.iloc[1:], levels.iloc[1:]
    dates = levels.index
    block = _block(dates, cfg)

    # --- targets ---------------------------------------------------------------------------
    p = levels[target].to_numpy(float)
    T, n_h = len(p), len(horizons)
    y_raw = np.full((T, n_h), np.nan)
    true_price = np.full((T, n_h), np.nan)
    target_dates = np.full((T, n_h), np.datetime64("NaT", "ns"))
    for j, h in enumerate(horizons):
        true_price[:-h, j] = p[h:]
        target_dates[:-h, j] = dates.values[h:]
        y_raw[:-h, j] = np.log(p[h:] / p[:-h])
        crosses = np.zeros(T, bool)
        crosses[:-h] = _block(pd.DatetimeIndex(dates.values[h:]), cfg) != block[:-h]
        y_raw[crosses, j] = np.nan                      # target lies in a later block: mask it

    # --- scaling (training rows only) -------------------------------------------------------
    if stats is None:
        train_rows = np.where(block == 0)[0]
        seen = train_rows[short[AVAILABLE_FLAG].to_numpy()[train_rows] > 0]      # supply: observed rows
        l_mean, l_std = _standardise(long, train_rows)
        s_mean, s_std = _standardise(short, train_rows)
        if len(seen):
            sup = [short.columns.get_loc(c) for c in SUPPLY_COLUMNS]
            m, s = _standardise(short.iloc[:, sup], seen)
            s_mean[sup], s_std[sup] = m, s
        flag = short.columns.get_loc(AVAILABLE_FLAG)
        s_mean[flag], s_std[flag] = 0.0, 1.0                                     # keep the flag 0/1
        y_mean, y_std = np.nanmean(y_raw[train_rows], axis=0), np.nanstd(y_raw[train_rows], axis=0)
        stats = {k: v.tolist() for k, v in dict(long_mean=l_mean, long_std=l_std, short_mean=s_mean,
                                                short_std=s_std, y_mean=y_mean, y_std=y_std).items()}
    st = {k: np.asarray(v, float) for k, v in stats.items()}
    x_long = ((long.to_numpy(float) - st["long_mean"]) / st["long_std"]).astype(np.float32)
    x_short = ((short.to_numpy(float) - st["short_mean"]) / st["short_std"]).astype(np.float32)
    if use_ohlcv:                                   # missing -> training mean (0), extremes clipped
        k = [short.columns.get_loc(c) for c in OHLCV_COLUMNS]
        x_short[:, k] = np.clip(np.nan_to_num(x_short[:, k], nan=0.0), -5, 5)
    y = ((y_raw - st["y_mean"]) / st["y_std"]).astype(np.float32)

    # --- chart images: latest chart ending on or before the origin --------------------------
    images, chart_dates = load_charts(cfg)
    m = pd.merge_asof(pd.DataFrame({"d": dates.astype("datetime64[ns]")}), pd.DataFrame({"d": chart_dates, "k": np.arange(len(chart_dates))}),
                      on="d", direction="backward", tolerance=pd.Timedelta(days=cfg["charts"]["max_stale_days"]))
    chart_idx = m["k"].fillna(-1).to_numpy(int)

    # --- usable origins ---------------------------------------------------------------------
    need = max(cfg["model"]["long_memory"]["lookback"], cfg["model"]["short_memory"]["lookback"]) - 1
    ok = (np.arange(T) >= need) & (chart_idx >= 0) & ~np.isnan(y).all(axis=1) \
        & ~np.isnan(x_long).any(axis=1) & ~np.isnan(x_short).any(axis=1)
    splits = {name: np.where(ok & (block == b))[0] for b, name in enumerate(SPLITS)}

    return Prepared(dates, x_long, x_short, chart_idx, images, y, p, true_price, target_dates,
                    splits, {k: list(map(float, v)) for k, v in stats.items()},
                    list(long.columns), list(short.columns), horizons)


class WindowDataset(Dataset):
    """Cuts the long and short windows ending at each origin on the fly (no copies in memory)."""

    def __init__(self, data: Prepared, split: str, cfg: dict):
        self.d, self.idx = data, data.splits[split]
        self.Ll = cfg["model"]["long_memory"]["lookback"]
        self.Ls = cfg["model"]["short_memory"]["lookback"]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i, d = self.idx[k], self.d
        return (torch.from_numpy(d.x_long[i - self.Ll + 1: i + 1]),
                torch.from_numpy(d.x_short[i - self.Ls + 1: i + 1]),
                torch.from_numpy(d.images[d.chart_idx[i]]),
                torch.from_numpy(d.y[i]))


def price_metrics(data: Prepared, split: str, y_scaled: np.ndarray) -> pd.DataFrame:
    """Performance indices per horizon, in USD per barrel, from standardised predictions."""
    idx = data.splits[split]
    pred_price = data.price[idx, None] * np.exp(data.returns(y_scaled))
    rows = []
    for j, h in enumerate(data.horizons):
        true, pred, base = data.true_price[idx, j], pred_price[:, j], data.price[idx]
        ok = ~np.isnan(data.y[idx, j])
        err = pred[ok] - true[ok]
        move = np.sign(true[ok] - base[ok])
        nz = move != 0                                   # zero moves are forward-filled holidays
        rows.append({"horizon": h, "n": int(ok.sum()),
                     "rmse_usd": float(np.sqrt(np.mean(err ** 2))),
                     "mae_usd": float(np.mean(np.abs(err))),
                     "mape_pct": float(100 * np.mean(np.abs(err) / true[ok])),
                     "dir_acc": float(np.mean(np.sign(pred[ok] - base[ok])[nz] == move[nz]))})
    return pd.DataFrame(rows)


if __name__ == "__main__":                               # quick look at the prepared data
    d = prepare(load_config())
    print("long inputs :", d.long_cols)
    print("short inputs:", d.short_cols)
    for s in SPLITS:
        ix = d.splits[s]
        print(f"{s:<5} {len(ix):>5} origins  {d.dates[ix[0]].date()} .. {d.dates[ix[-1]].date()}")
