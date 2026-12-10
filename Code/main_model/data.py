"""
Inputs and targets of the main model.

Conventions
  * Row t holds what is known at the close of day t (the forecast origin).
  * Target for horizon h: the log return log(P[t+h] / P[t]) of WTI, one column per horizon
    (or the price P[t+h] itself with data.target_transform: level).
  * A sample belongs to train / val / test by its ORIGIN date. A target whose date falls in a
    later block is masked (NaN), so no training target lies in validation or test.
  * Means and standard deviations come from training rows only and are saved with the model,
    so test.py scales the data exactly as train.py did.

Three inputs per origin t
  x_long   (long_lookback, n_long)    WTI + FRED/Yahoo drivers, as log returns (differences for rates)
  x_short  (short_lookback, n_short)  WTI log return + Hormuz supply features from the satellite images
                                      + Geopolitical Risk index (data.gpr: enabled, lag_days, weekend)
  chart    (H, W)                     the latest WTI chart image (ending at most max_stale_days before t)

Transformations (data.inputs and data.target_transform; growth everywhere is the default)
  data.inputs.market  growth | level    the FRED / Yahoo series and WTI's own input
  data.inputs.supply  growth | level    the four Hormuz supply quantities
  data.inputs.gpr     growth | level    the three Geopolitical Risk series
  data.inputs.trends  growth | level    the Google Trends series (level leaks the future 0-100 scale)
  data.target_transform
    growth  the network predicts g = log(P[t+h] / P[t]); last step P_hat[t+h] = P[t] * exp(g_hat),
            with P[t] the last observed price (for h = 1, the value one day before the target date)
    level   the network predicts P[t+h] directly (standardised), no conversion
  Every model is scored on the price in USD/bbl (Prepared.to_price), so the RMSEs are comparable.

As growths:
  Prices, indices, FX           log(x[t] / x[t-1])
  Interest rates, breakeven      x[t] - x[t-1]   (daily change in percentage points; a log growth of a
                                 rate near zero explodes: 10y breakeven 0.40 -> 0.04 on 2008-11-20 is
                                 -230%, against a daily change of -0.36 points)
  Hormuz supply quantities       log((1 + x[t]) / (1 + x[t-1]))   (log1p: the counts can be 0)
  Geopolitical Risk (GPR_*)      log((1 + x[t]) / (1 + x[t-1]))   (log1p: quiet days can be 0)
  Google Trends (TR_*)           log((1 + x[t]) / (1 + x[t-1]))   weekly: 0 except the day a new week arrives
  Kept as they are               HZ_OBS_AGE_D (days since the last satellite pass, bounded 0-23) and the
                                 0/1 availability flag: neither is a quantity that can grow.
Levels such as the WTI price are close to a unit root (main_model/stationarity.py); growths are
stationary, so the network never sees an input drift outside the range it was trained on. Supply
growths are mostly 0 (values are held between satellite passes) with jumps on pass days, so their
standardised values are clipped to +-5. As levels, every series enters as its raw value
(standardised with the training mean and standard deviation).

Interactions (data.interactions: true): after scaling, every exogenous input is multiplied by WTI's
own input of the same day (z-score x z-score) and the products are added as extra inputs:
  long memory   each FRED / Yahoo driver x WTI            -> {name}_xWTI
  short memory  each Hormuz supply quantity x WTI         -> {name}_xWTI
A product is large when the driver and oil move strongly together (same sign) or against each other.
Products are capped like every other input.

Capping (data.input_clip, default 5): after standardising, every input of x_long and x_short is
clipped to +-input_clip standard deviations. Crash days such as April 2020 (WTI daily return about
-17 sd) otherwise feed one enormous value through every time step of the window, which can blow up
the LSTM / TDNN activations and gradients. The cap keeps the sign and the "extreme day" information
and changes 0.3% of the long and 0.05% of the short training values. The target y is NOT capped:
the model is still scored on the true returns. null switches the cap off.

Optional (model.short_memory.ohlcv_features: true): four daily numbers from WTI futures OHLCV, the
information a chart is drawn from, added to x_short:
  OHLC_RANGE      (high - low) / close              intraday volatility
  OHLC_CLOSE_LOC  (close - low) / (high - low)      where the close sits in the day's range
  OHLC_GAP        log(open / previous close)        overnight gap
  OHLC_VOL_CHG    log(volume / 20-day mean volume)  unusual trading activity
Values that cannot be computed (non-positive prices in April 2020, missing volume) are set to the
training mean, and standardised values are clipped to +-5.

Optional (data.kalman.enabled: true): filtered states of the K3v futures-curve model
(input_models/curve/kim_rolling.py), refitted per period on 2000 .. split.train_end, so the states of the
validation and test rows are out of sample. Four long-memory inputs: chi_f (fast factor, the front
spread), chi_s (slow factor, inventories), p_stress (filtered probability of the high-variance regime)
as levels, and the weekly change of xi (the random-walk level). Each day gets the states of the latest
week that ended strictly before it (the previous Friday), so nothing from the same week leaks in.
Days before the first filtered week get the training mean (0 after scaling).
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
SUPPLY_GROWTH_COLUMNS = ["HZ_SAT_FLOW_MBD", "HZ_SAT_ANCHOR_MBBL", "HZ_SAT_LARGE_N", "HZ_AIS_FLOW_MBD"]   # quantities
AVAILABLE_FLAG = "HZ_SAT_AVAILABLE"
SPLITS = ("train", "val", "test")
OHLCV_COLUMNS = ["OHLC_RANGE", "OHLC_CLOSE_LOC", "OHLC_GAP", "OHLC_VOL_CHG"]
GPR_COLUMNS = ["GPR", "GPR_ACT", "GPR_THREAT"]


@dataclass
class Prepared:
    dates: pd.DatetimeIndex
    x_long: np.ndarray          # (T, n_long)   standardised
    x_short: np.ndarray         # (T, n_short)  standardised
    chart_idx: np.ndarray       # (T,)          row in `images`, -1 if no chart
    images: np.ndarray          # (N, H, W)     uint8
    y: np.ndarray               # (T, n_h)      standardised target (log return or price), NaN = masked
    price: np.ndarray           # (T,)          WTI at the origin
    true_price: np.ndarray      # (T, n_h)      WTI at t + h
    target_dates: np.ndarray    # (T, n_h)
    splits: dict                # name -> origin row indices
    stats: dict                 # scaling statistics (saved in the checkpoint)
    long_cols: list
    short_cols: list
    horizons: list
    target_transform: str = "growth"

    def returns(self, y_scaled: np.ndarray) -> np.ndarray:
        """Standardised model outputs -> log returns (growth target only)."""
        if self.target_transform != "growth":
            raise ValueError("returns() needs a growth target; use to_price()")
        return y_scaled * self.stats["y_std"] + self.stats["y_mean"]

    def to_price(self, rows: np.ndarray, y_scaled: np.ndarray) -> np.ndarray:
        """Standardised model outputs at origin rows -> forecast prices in USD/bbl, (len(rows), n_h)."""
        v = y_scaled * np.asarray(self.stats["y_std"]) + np.asarray(self.stats["y_mean"])
        if self.target_transform == "level":
            return v
        return self.price[rows, None] * np.exp(v)          # growth -> level from the last observed price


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


KALMAN_COLUMNS = ["KAL_chi_f", "KAL_chi_s", "KAL_p_stress", "KAL_d_xi"]


def kalman_states(cfg: dict, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """K3v filtered states from the refit on 2000 .. split.train_end, as of the previous week's close."""
    fit_end = int(str(cfg["split"]["train_end"])[:4])
    f = path(cfg, "results_dir", "curve", "rolling", f"states_K3v_fit{fit_end}.csv")
    if not f.exists():
        raise SystemExit(f"{f} missing: run python -m input_models.curve.kim_rolling --fit-end {fit_end}")
    st = pd.read_csv(f, index_col=0, parse_dates=True)
    w = pd.DataFrame({"KAL_chi_f": st.chi_f, "KAL_chi_s": st.chi_s, "KAL_p_stress": st.p_stress,
                      "KAL_d_xi": st.xi.diff()}).dropna()
    m = pd.merge_asof(pd.DataFrame({"d": dates.astype("datetime64[ns]")}),
                      w.rename_axis("d").reset_index().astype({"d": "datetime64[ns]"}),
                      on="d", direction="backward", allow_exact_matches=False)
    return m.drop(columns="d").set_index(dates)


def _block(dates: pd.DatetimeIndex, cfg: dict) -> np.ndarray:
    tr, va = pd.Timestamp(cfg["split"]["train_end"]), pd.Timestamp(cfg["split"]["val_end"])
    return np.select([dates <= tr, dates <= va], [0, 1], 2)


def _standardise(x: pd.DataFrame, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sub = x.to_numpy(float)[rows]
    mean, std = np.nanmean(sub, axis=0), np.nanstd(sub, axis=0)
    return mean, np.where(std > 1e-8, std, 1.0)


def transforms(cfg: dict) -> tuple[dict, str]:
    """Input transformation per group and the target transformation (older configs included)."""
    d = cfg["data"]
    inp = d.get("inputs", {})
    t = {"market": inp.get("market", "growth"),
         "supply": inp.get("supply", "growth" if d.get("supply_as_growth", True) else "level"),
         "gpr": inp.get("gpr", "growth"),
         "trends": inp.get("trends", "growth")}
    target = d.get("target_transform", "growth")
    for k, v in [*t.items(), ("target", target)]:
        if v not in ("growth", "level"):
            raise SystemExit(f"{k} transformation must be growth or level, not {v!r}")
    return t, target


def prepare(cfg: dict, stats: dict | None = None) -> Prepared:
    target = cfg["data"]["target"]
    tf, target_tf = transforms(cfg)
    horizons = cfg["model"]["horizons"]
    levels = load_levels(cfg)
    market_cols = [c for c in list(cfg["data"]["fred_series"]) + list(cfg["data"]["yahoo_tickers"])]
    market_cols = [target] + [c for c in market_cols if c != target]

    # --- features --------------------------------------------------------------------------
    if tf["market"] == "growth":
        long = pd.DataFrame({c: levels[c].diff() if c in RATE_COLUMNS else np.log(levels[c]).diff()
                             for c in market_cols}, index=levels.index)
        own = long[[target]].add_suffix("_RET")
    else:
        long = levels[market_cols].astype(float).copy()
        own = long[[target]].add_suffix("_LVL")
    supply = levels[SUPPLY_COLUMNS].copy()
    supply_growth = tf["supply"] == "growth"
    if supply_growth:                               # daily log growth; log1p because counts can be 0
        supply[SUPPLY_GROWTH_COLUMNS] = np.log1p(supply[SUPPLY_GROWTH_COLUMNS]).diff()
    short = pd.concat([own, supply, levels[[AVAILABLE_FLAG]]], axis=1)
    if cfg["data"].get("gpr", {}).get("enabled", False):     # rebuilt with this run's lag / weekend
        from data_collection.build_dataset import gpr_levels
        gpr = gpr_levels(cfg, levels.index)[GPR_COLUMNS]
        short = pd.concat([short, np.log1p(gpr).diff() if tf["gpr"] == "growth" else gpr], axis=1)
    if cfg["data"].get("trends", {}).get("enabled", False):  # Google Trends, weekly -> business days
        from data_collection.build_dataset import trends_levels
        tr = trends_levels(cfg, levels.index)
        short = pd.concat([short, np.log1p(tr).diff() if tf["trends"] == "growth" else tr], axis=1)
    use_ohlcv = cfg["model"]["short_memory"].get("ohlcv_features", False)
    if use_ohlcv:
        short = pd.concat([short, ohlcv_features(cfg, levels.index)], axis=1)
    use_kalman = cfg["data"].get("kalman", {}).get("enabled", False)
    if use_kalman:
        long = pd.concat([long, kalman_states(cfg, levels.index)], axis=1)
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
        y_raw[:-h, j] = np.log(p[h:] / p[:-h]) if target_tf == "growth" else p[h:]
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
    if use_kalman:                                  # before the first filtered week -> training mean (0)
        k = [long.columns.get_loc(c) for c in KALMAN_COLUMNS]
        x_long[:, k] = np.nan_to_num(x_long[:, k], nan=0.0)
    if supply_growth:                               # pass-day jumps in otherwise-zero growth series
        k = [short.columns.get_loc(c) for c in SUPPLY_GROWTH_COLUMNS]
        x_short[:, k] = np.clip(x_short[:, k], -5, 5)
    cap = cfg["data"].get("input_clip", 5)
    if cap is not None:                             # extreme days (e.g. April 2020) -> +-cap sd
        np.clip(x_long, -cap, cap, out=x_long)
        np.clip(x_short, -cap, cap, out=x_short)    # NaN stays NaN; the 0/1 flag is unaffected
    long_cols, short_cols = list(long.columns), list(short.columns)
    if cfg["data"].get("interactions", False):      # exogenous x WTI's own input, on the scaled values
        lim = cap if cap is not None else np.inf
        k = [short_cols.index(c) for c in SUPPLY_GROWTH_COLUMNS]
        x_long = np.concatenate([x_long, np.clip(x_long[:, 1:] * x_long[:, :1], -lim, lim)], axis=1)
        x_short = np.concatenate([x_short, np.clip(x_short[:, k] * x_short[:, :1], -lim, lim)], axis=1)
        long_cols += [f"{c}_xWTI" for c in long.columns[1:]]
        short_cols += [f"{c}_xWTI" for c in SUPPLY_GROWTH_COLUMNS]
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
                    long_cols, short_cols, horizons, target_tf)


def long_window(cfg: dict) -> int:
    """Days of x_long cut per origin: the longest window of the long branch, the gamma branch and the
    feedback gamma memory (main_model/model.py). Usable origins still follow the long lookback."""
    from main_model.model import feedback_cfg, gamma_cfg
    n = cfg["model"]["long_memory"]["lookback"]
    ga, fb = gamma_cfg(cfg), feedback_cfg(cfg)
    if ga["enabled"]:
        n = max(n, ga["lookback"])
    if fb["enabled"] and fb["memory"] == "gamma":
        n = max(n, fb["lookback"])
    return n


class WindowDataset(Dataset):
    """Cuts the long and short windows ending at each origin on the fly (no copies in memory).

    When a gamma memory needs a longer window than the long lookback, days before the data start are
    zeros (the training mean) and missing values inside the longer window are zeros as well.
    """

    def __init__(self, data: Prepared, split: str, cfg: dict):
        self.d, self.idx = data, data.splits[split]
        self.Ll = long_window(cfg)
        self.extended = self.Ll > cfg["model"]["long_memory"]["lookback"]
        self.Ls = cfg["model"]["short_memory"]["lookback"]

    def __len__(self):
        return len(self.idx)

    def _long(self, i: int) -> np.ndarray:
        lo = i - self.Ll + 1
        if not self.extended:
            return self.d.x_long[lo: i + 1]
        x = np.nan_to_num(self.d.x_long[max(lo, 0): i + 1])
        return np.pad(x, ((-lo, 0), (0, 0))) if lo < 0 else x

    def __getitem__(self, k):
        i, d = self.idx[k], self.d
        return (torch.from_numpy(self._long(i)),
                torch.from_numpy(d.x_short[i - self.Ls + 1: i + 1]),
                torch.from_numpy(d.images[d.chart_idx[i]]),
                torch.from_numpy(d.y[i]))


def price_metrics(data: Prepared, split: str, y_scaled: np.ndarray) -> pd.DataFrame:
    """Performance indices per horizon, in USD per barrel, from standardised predictions."""
    idx = data.splits[split]
    return usd_metrics(data, split, data.to_price(idx, y_scaled))


def usd_metrics(data: Prepared, split: str, pred_price: np.ndarray) -> pd.DataFrame:
    """Performance indices per horizon from forecast prices (len(split rows), n_h) in USD/bbl."""
    idx = data.splits[split]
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
