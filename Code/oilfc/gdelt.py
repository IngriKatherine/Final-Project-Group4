"""GDELT news features and datasets for the price-only vs price + news GRU.

Timing convention (the leakage-critical part)
---------------------------------------------
* A forecast is made at the close of WTI trading day t (NYMEX settlement, 14:30 ET =
  18:30 or 19:30 UTC). Row t of every input must be known by then.
* GDELT timelines are daily. Row t uses only GDELT days d with
      previous trading day <= d <= t - 1 (calendar days),
  i.e. news is lagged by one full day, and news from Friday, Saturday and Sunday is pooled
  into Monday's row. Day t - 1 ends before t's settlement whether GDELT days are UTC (its
  convention) or US Eastern, so no row sees news published after its forecast time.
* A GDELT day is missing when the API returned no row, or when GDELT monitored fewer than
  `degraded_fraction` of its trailing `degraded_window`-day median of articles (feed outage).
  The median uses earlier days only.
* A row with no valid GDELT day carries the last valid values for up to `carry_rows` rows;
  after that its news inputs are set to the training mean (0 after scaling). GDELT outages
  say nothing about oil prices, and a missing-data flag would be almost always 0 in training,
  so the network could not learn what it means.

Datasets (same conventions as oilfc/data.py and oilfc/cra_data.py)
------------------------------------------------------------------
* Target at origin t for horizon h: log P_{t+h} - log P_t, on the WTI trading calendar.
* A sample belongs to train / val / test / holdout by its TARGET date.
* Both configurations use exactly the same samples; scalers are fit on training rows only.
* Origins whose window or target touches the interpolated 2020-04-20 WTI price are dropped
  from training and validation (oilfc/cra_data.loss_mask).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .cra_data import loss_mask
from .utils import CODE_DIR, path

NEWS_FEATURES = ["news_share", "d_news_share", "tone", "tone_mean5"]


# -----------------------------------------------------------------------------
# Raw GDELT files -> one row per GDELT day
# -----------------------------------------------------------------------------
def _read_timeline(f) -> pd.DataFrame:
    df = pd.read_csv(f, encoding="utf-8-sig")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.pivot_table(index="Date", columns="Series", values="Value", aggfunc="first")


class NewsDataMissing(FileNotFoundError):
    pass


def load_daily(cfg: dict) -> pd.DataFrame:
    """Columns: articles, total, tone (raw API values), indexed by GDELT day.

    Reads the files written by 25_gdelt_fetch.py in data/gdelt/raw/ (not its subfolders).
    """
    raw = path(cfg, "gdelt_raw_dir")
    vol_files = sorted(raw.glob("timelinevolraw_*.csv"))
    tone_files = sorted(raw.glob("timelinetone_*.csv"))
    need_tone = cfg["gdelt"].get("require_tone", True)
    if not vol_files or (need_tone and not tone_files):
        raise NewsDataMissing(f"GDELT volume{' and tone' if need_tone else ''} files are needed in {raw} "
                              f"(found {len(vol_files)} volume, {len(tone_files)} tone)")
    vol = pd.concat([_read_timeline(f) for f in vol_files])
    if not need_tone:                                       # attention-only experiment: no tone used
        vol = vol.rename(columns={"Article Count": "articles", "Total Monitored Articles": "total"})
        daily = vol[["articles", "total"]].assign(tone=np.nan)
        return daily[~daily.index.duplicated(keep="last")].sort_index()
    tone = pd.concat([_read_timeline(f) for f in tone_files])
    vol = vol.rename(columns={"Article Count": "articles", "Total Monitored Articles": "total"})
    if tone.shape[1] != 1:
        raise ValueError(f"unexpected tone series {list(tone.columns)}")
    daily = vol[["articles", "total"]].join(tone.iloc[:, 0].rename("tone"), how="outer")
    daily = daily[~daily.index.duplicated(keep="last")].sort_index()
    return daily


def flag_valid(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Reindex to every calendar day and add `valid` (bool). Uses past days only."""
    g = cfg["gdelt"]
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    d = daily.reindex(full)
    ref = d["total"].rolling(g["degraded_window"], min_periods=20).median().shift(1)
    degraded = d["total"] < g["degraded_fraction"] * ref
    d["valid"] = d["articles"].notna() & d["total"].notna() & (d["total"] > 0) & ~degraded.fillna(False)
    # tone is undefined on a day without matching articles
    d.loc[d["articles"].fillna(0) <= 0, "tone"] = np.nan
    return d


# -----------------------------------------------------------------------------
# GDELT days -> WTI trading rows
# -----------------------------------------------------------------------------
def row_of_day(days: pd.DatetimeIndex, cal: pd.DatetimeIndex) -> np.ndarray:
    """Index of the trading row that first uses GDELT day d: the first trading day t > d."""
    return cal.searchsorted(days, side="right")


def news_on_calendar(d: pd.DataFrame, cal: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    """Raw (unscaled) news features per trading row, plus `news_valid` and `n_days`."""
    g = cfg["gdelt"]
    v = d[d["valid"]].copy()
    v["row"] = row_of_day(v.index, cal)
    v = v[v["row"] < len(cal)]
    v["tone_x_art"] = v["tone"].fillna(0) * v["articles"]
    agg = v.groupby("row").agg(articles=("articles", "sum"), total=("total", "sum"),
                               tone_x_art=("tone_x_art", "sum"), n_days=("articles", "size"))
    out = pd.DataFrame(index=np.arange(len(cal)))
    out = out.join(agg)
    out["news_valid"] = out["n_days"].fillna(0) > 0
    share = np.log(out["articles"] / out["total"] * 1e4 + 1e-3)
    tone = out["tone_x_art"] / out["articles"].where(out["articles"] > 0)
    f = pd.DataFrame({"news_share": share.where(out["news_valid"]),
                      "tone": tone.where(out["news_valid"])})
    f = f.ffill(limit=g["carry_rows"])
    f["d_news_share"] = f["news_share"].diff()
    f["tone_mean5"] = f["tone"].rolling(g["tone_mean_rows"], min_periods=1).mean()
    f["news_valid"] = out["news_valid"].values
    f["n_days"] = out["n_days"].fillna(0).astype(int).values
    f.index = cal
    return f[NEWS_FEATURES + ["news_valid", "n_days"]]


def build_news_features(cfg: dict, cal: pd.DatetimeIndex, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    daily = load_daily(cfg) if daily is None else daily
    return news_on_calendar(flag_valid(daily, cfg), cal, cfg)


# -----------------------------------------------------------------------------
# Market data and windows
# -----------------------------------------------------------------------------
def load_market(cfg: dict) -> pd.DataFrame:
    """WTI (2020-04-20 interpolated) and the `interp` flag, from 15_cra_fetch_data.py."""
    lv = pd.read_csv(CODE_DIR / cfg["paths"]["market_levels"], index_col=0, parse_dates=True)
    return lv[["WTI", "interp"]]


@dataclass
class GSplit:
    X: np.ndarray             # (N, lookback, n_features), scaled
    y: np.ndarray             # (N,), scaled target
    y_raw: np.ndarray
    base_price: np.ndarray
    true_price: np.ndarray
    origin_dates: pd.DatetimeIndex
    target_dates: pd.DatetimeIndex


@dataclass
class GPrepared:
    splits: dict[str, GSplit]
    features: list[str]
    y_scaler: StandardScaler

    def inverse_y(self, y_scaled) -> np.ndarray:
        return self.y_scaler.inverse_transform(np.asarray(y_scaled).reshape(-1, 1)).ravel()


def feature_frame(lv: pd.DataFrame, news: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=lv.index)
    f["r_wti"] = np.log(lv["WTI"]).diff()
    return f.join(news[NEWS_FEATURES])


def build_gdelt_datasets(cfg: dict, lv: pd.DataFrame, feats: pd.DataFrame, features: list[str],
                         h: int) -> GPrepared:
    s = cfg["split"]
    L = cfg["framing"]["lookback"]
    first = pd.Timestamp(s["first_origin"])
    train_end, val_end, test_end = (pd.Timestamp(s[k]) for k in ("train_end", "val_end", "test_end"))

    lp = np.log(lv["WTI"])
    y = (lp.shift(-h) - lp).values
    tdate = pd.Series(lv.index, index=lv.index).shift(-h)
    price, fut = lv["WTI"].values, lv["WTI"].shift(-h).values
    ok = loss_mask(lv, h, cfg["interp_exclusion_rows"])

    F = feats[features]
    in_range = lv.index >= first
    start = int(np.argmax(in_range))                          # first row with lagged news
    interp = lv["interp"].astype(bool)
    touched = (interp | interp.shift(1, fill_value=False)).values  # returns into / out of the fake price
    train_rows = in_range & (lv.index <= train_end) & ~touched
    # StandardScaler ignores NaN per column, so a missing news day never changes the price column's scaling
    x_scaler = StandardScaler().fit(F.loc[train_rows].values)
    X_all = x_scaler.transform(F.values)
    X_all = np.nan_to_num(X_all, nan=0.0).astype(np.float32)  # missing news -> training mean
    # r_wti is never missing after the first row, so only news can hit the line above

    idx = np.arange(start + L - 1, len(lv))
    idx = idx[~np.isnan(y[idx])]
    td = pd.DatetimeIndex(tdate.values[idx])
    masks = {
        "train": (td <= train_end) & ok[idx],
        "val": (td > train_end) & (td <= val_end) & ok[idx],
        "test": (td > val_end) & (td <= test_end),
        "holdout": td > test_end,
    }
    y_scaler = StandardScaler().fit(y[idx[masks["train"]]].reshape(-1, 1))
    splits = {}
    for name, m in masks.items():
        ii = idx[m]
        splits[name] = GSplit(
            X=np.stack([X_all[i - L + 1: i + 1] for i in ii]) if len(ii) else np.empty((0, L, len(features)), np.float32),
            y=y_scaler.transform(y[ii].reshape(-1, 1)).ravel().astype(np.float32),
            y_raw=y[ii],
            base_price=price[ii],
            true_price=fut[ii],
            origin_dates=pd.DatetimeIndex(lv.index[ii]),
            target_dates=pd.DatetimeIndex(tdate.values[ii]),
        )
    for name in ("test", "holdout"):
        sp = splits[name]
        if (sp.true_price <= 0).any() or (sp.base_price <= 0).any():
            raise ValueError(f"nonpositive WTI price in the {name} period")
    return GPrepared(splits, list(features), y_scaler)
