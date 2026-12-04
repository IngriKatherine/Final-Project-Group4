"""
oilfc/cnn_feature.py  -  The image CNN's P(up) as an input to the LSTMs (owner: image CNN)

Why walk-forward
----------------
The CNN of 09_image_cnn.py is trained on our own data and memorises its training
charts: its in-sample P(up) is close to perfect, its out-of-sample P(up) is close to a
coin flip. Fed into an LSTM, in-sample values would teach the LSTM to trust a feature
that is useless in the test period. So every value the LSTM sees, in training rows as
well as test rows, must be OUT OF SAMPLE for the CNN:

    for each calendar year Y: train the CNN only on charts whose TARGET date is before
    1 January Y (chronological validation tail, h-row purge), then predict every chart
    dated in Y. Average P(up) over seeds.

Chronos (issue #10) does not need this because it is pretrained and never saw our data.

Conventions
-----------
* Chart k is dated on its last day, so P(up) for date t uses only prices known at the
  close of t. "Up" means close_{t+h} >= close_t, h trading rows ahead in the OHLCV file
  (zero-change targets are dropped from training).
* One feature file serves both pipelines. Each aligns it to its own calendar with
  cra_data.asof_on_calendar: the value of the last chart dated on or before day t,
  NaN if that chart is more than `staleness_rows` calendar rows old.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .cra_data import asof_on_calendar
from .data import SplitData, Prepared, feature_columns, load_levels, make_features, make_target
from .utils import path

DEFAULTS = {
    "first_year": 2005,       # first year with a feature value; the CNN for it trains on 2000-09 .. 2004
    "min_train": 300,         # skip a year (feature NaN) if fewer training charts than this
    "staleness_rows": 5,
    "seeds": None,            # default: experiments.seeds of config.yaml
    "horizons": None,         # default: union of config.yaml and cra_config.yaml horizons
}
COLUMN = "CNN_UP"             # column name in the original pipeline (cra pipeline: "cnn_up")


def settings(cfg: dict) -> dict:
    return {**DEFAULTS, **cfg.get("cnn_feature", {})}


def feature_file(cfg: dict):
    return path(cfg, "results_dir", "cnn_feature", "cnn_prob.csv")


# -----------------------------------------------------------------------------
# Walk-forward samples
# -----------------------------------------------------------------------------
def chart_samples(ohlcv: pd.DataFrame, window: int, h: int) -> pd.DataFrame:
    """One row per chart: its date, the h-row-ahead target date and the up/down label.

    `ohlcv` must be the cleaned frame the charts were made from (chart k ends on row k + window - 1).
    Charts whose target lies beyond the data keep a NaN label: they still get a prediction.
    """
    close = ohlcv["Close"].to_numpy(float)
    dates = ohlcv.index
    end = np.arange(window - 1, len(ohlcv))                  # row of each chart's last day
    tgt = end + h
    has = tgt < len(ohlcv)
    base, true = close[end], np.where(has, close[np.minimum(tgt, len(close) - 1)], np.nan)
    df = pd.DataFrame({
        "img_idx": np.arange(len(end)),
        "date": dates[end],
        "target_date": pd.DatetimeIndex(np.where(has, dates[np.minimum(tgt, len(dates) - 1)], pd.NaT)),
        "base": base, "true": true,
    })
    df["true_up"] = np.where(has, (true >= base).astype(float), np.nan)
    df["tie"] = has & (true == base)
    return df


def year_split(samples: pd.DataFrame, year: int, h: int, val_frac: float):
    """Training pool = labelled, non-tied charts with target date before 1 Jan `year`."""
    pool = samples[samples.target_date.notna() & ~samples.tie
                   & (samples.target_date < pd.Timestamp(f"{year}-01-01"))]
    n_va = int(len(pool) * val_frac)
    tr = pool.iloc[: max(0, len(pool) - n_va - h)]          # h-row purge before the validation tail
    va = pool.iloc[len(pool) - n_va:]
    return tr, va


# -----------------------------------------------------------------------------
# Reading and aligning the feature
# -----------------------------------------------------------------------------
def load_cnn_prob(cfg: dict) -> pd.DataFrame:
    f = feature_file(cfg)
    if not f.exists():
        raise FileNotFoundError(f"{f} not found - run 22_image_cnn_feature.py first.")
    return pd.read_csv(f, parse_dates=["date"])


def cnn_on_calendar(cfg: dict, h: int, cal: pd.DatetimeIndex, prob: pd.DataFrame | None = None) -> pd.Series:
    """P(up) for horizon h on another calendar (last chart dated <= t)."""
    prob = load_cnn_prob(cfg) if prob is None else prob
    s = prob[prob.horizon == h].set_index("date")["prob_up"].dropna().sort_index()
    if s.empty:
        raise ValueError(f"no CNN probabilities for horizon {h} in {feature_file(cfg)}")
    return asof_on_calendar(s, pd.DatetimeIndex(cal), settings(cfg)["staleness_rows"])


# -----------------------------------------------------------------------------
# Original pipeline: build_datasets with one extra column
# -----------------------------------------------------------------------------
def build_datasets_cnn(cfg: dict, feature_set, horizon: int, cnn: pd.Series | None,
                       start: pd.Timestamp | None = None, levels: pd.DataFrame | None = None) -> Prepared:
    """Same as oilfc.data.build_datasets, plus:

    * `cnn` (a P(up) series on the levels calendar) appended as the LAST input column, or None
    * rows before `start` dropped, so the with- and without-CNN versions use identical samples
    """
    lookback = cfg["framing"]["lookback"]
    transform = cfg["framing"]["target_transform"]
    target = cfg["data"]["target"]
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    val_end = pd.Timestamp(cfg["split"]["val_end"])

    levels = load_levels(cfg) if levels is None else levels
    feats = make_features(levels, cfg)
    cols = feature_columns(cfg, feature_set, horizon, list(feats.columns))
    feats = feats[cols]
    if cnn is not None:
        feats = feats.assign(**{COLUMN: cnn.reindex(feats.index).values})
        cols = cols + [COLUMN]
    if start is not None:
        feats = feats.loc[feats.index >= start]
    if feats.isna().any().any():
        bad = feats.index[feats.isna().any(axis=1)]
        raise ValueError(f"missing inputs on {len(bad)} day(s), e.g. {[str(d.date()) for d in bad[:5]]}")

    y = make_target(levels, target, horizon, transform).reindex(feats.index)
    dates = feats.index
    target_dates = pd.Series(levels.index, index=levels.index).shift(-horizon).reindex(dates)
    price = levels[target].reindex(dates)
    future_price = levels[target].shift(-horizon).reindex(dates)

    x_scaler = StandardScaler().fit(feats.loc[dates <= train_end].values)
    X_all = x_scaler.transform(feats.values).astype(np.float32)

    valid = np.arange(lookback - 1, len(dates))
    valid = valid[~np.isnan(y.values[valid])]
    td = pd.DatetimeIndex(target_dates.values[valid])
    masks = {"train": td <= train_end, "val": (td > train_end) & (td <= val_end), "test": td > val_end}
    y_scaler = StandardScaler().fit(y.values[valid][masks["train"]].reshape(-1, 1))

    splits = {}
    for name, m in masks.items():
        idx = valid[m]
        X = np.stack([X_all[i - lookback + 1: i + 1] for i in idx]) if len(idx) else \
            np.empty((0, lookback, len(cols)), np.float32)
        y_raw = y.values[idx].astype(np.float64)
        splits[name] = SplitData(
            X=X, y=y_scaler.transform(y_raw.reshape(-1, 1)).ravel().astype(np.float32), y_raw=y_raw,
            base_price=price.values[idx], true_price=future_price.values[idx],
            origin_dates=pd.DatetimeIndex(dates[idx]), target_dates=pd.DatetimeIndex(target_dates.values[idx]))
    name = feature_set if isinstance(feature_set, str) else "custom"
    return Prepared(splits, cols, y_scaler, x_scaler, horizon, lookback,
                    meta={"feature_set": name, "cnn": cnn is not None, "start": str(start)})
