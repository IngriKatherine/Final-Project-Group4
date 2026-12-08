"""Forecast time machine: the main model WE trained (Code/results/main_model.pt) run live for one day of the
2026 test year, using only the data that existed on that day.

For an origin day t the network reads
    long memory   the last 250 business days of WTI and 12 market drivers (daily growth, standardised)
    short memory  the last 20 days of WTI growth, Hormuz satellite supply (+ AIS) and the GPR index
and outputs three standardised log-growth forecasts g(h), h = 1, 5, 20, turned into prices with
    P_hat(t + h) = P(t) * exp(g(h) * std_h + mean_h)
(main_model/data.py, Prepared.to_price). The inputs are rebuilt with the training-set scaling statistics
stored in the checkpoint, exactly as main_model/test.py does, so the live numbers equal the saved test run.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parents[1]
CODE = ROOT / "Code"
RESULTS = CODE / "results"
CKPT = RESULTS / "main_model.pt"
CLOSURE = pd.Timestamp("2026-02-28")
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))


@dataclass
class Forecaster:
    model: object
    data: object            # main_model.data.Prepared
    cfg: dict
    ds: object              # WindowDataset of the test split
    test_dates: pd.DatetimeIndex
    raw: pd.DataFrame       # Data/processed/levels.csv: prices and supply in their own units, for display
    info: dict


def load_forecaster(ckpt_file: str | Path = CKPT) -> Forecaster:
    import torch
    from main_model.data import WindowDataset, load_levels, prepare
    from main_model.model import build_model

    ckpt_file = Path(ckpt_file)
    if not ckpt_file.exists():
        raise FileNotFoundError(ckpt_file)
    ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    data = prepare(cfg, stats=ck["stats"])
    model = build_model(data, cfg)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ds = WindowDataset(data, "test", cfg)
    m = cfg["model"]
    info = dict(epoch=ck.get("epoch"), n_params=int(sum(p.numel() for p in model.parameters())),
                long=f"{m['long_memory'].get('type', 'lstm').upper()}, {m['long_memory']['lookback']} days",
                short=f"LSTM, {m['short_memory']['lookback']} days", long_cols=data.long_cols,
                short_cols=data.short_cols, horizons=list(data.horizons))
    return Forecaster(model, data, cfg, ds, pd.DatetimeIndex(data.dates[data.splits["test"]]), load_levels(cfg), info)


def nearest_origin(fc: Forecaster, date) -> pd.Timestamp:
    """The test day on or before `date` (forecasts are made at the close of a business day)."""
    date = pd.Timestamp(date)
    before = fc.test_dates[fc.test_dates <= date]
    return before[-1] if len(before) else fc.test_dates[0]


def forecast(fc: Forecaster, date) -> dict:
    """One live forward pass for the origin day on or before `date`."""
    import torch

    origin = nearest_origin(fc, date)
    k = int(np.where(fc.test_dates == origin)[0][0])
    i = int(fc.data.splits["test"][k])
    xl, xs, im, _ = fc.ds[k]
    with torch.no_grad():
        y = fc.model(xl[None], xs[None], im[None]).numpy()
    d = fc.data
    pred = d.to_price(np.array([i]), y)[0]
    actual = d.true_price[i].astype(float)
    tdates = pd.DatetimeIndex(d.target_dates[i])
    return dict(origin=origin, price=float(d.price[i]), horizons=list(d.horizons), forecast=pred.astype(float).tolist(),
                actual=actual.tolist(), target_dates=tdates, growth_pct=(100 * (pred / d.price[i] - 1)).tolist(),
                short_window=fc.raw.loc[:origin].tail(fc.cfg["model"]["short_memory"]["lookback"]))


def history(fc: Forecaster, origin: pd.Timestamp, before: int = 120, after: int = 25) -> tuple[pd.Series, pd.Series]:
    """WTI up to the origin (what the model knew) and after it (what happened)."""
    w = fc.raw[fc.cfg["data"]["target"]].dropna()
    return w.loc[:origin].tail(before), w.loc[origin:].iloc[1:after + 1]


def preset_dates(fc: Forecaster) -> dict[str, pd.Timestamp]:
    t = fc.test_dates
    w = fc.raw[fc.cfg["data"]["target"]].reindex(t)
    move = np.log(w).diff().abs()
    out = {"Last day before the strait closed": t[t < CLOSURE][-1] if (t < CLOSURE).any() else t[0],
           "First trading day after the closure": t[t >= CLOSURE][0] if (t >= CLOSURE).any() else t[-1],
           "Biggest one-day move of 2026": move.idxmax(),
           "2026 price peak": w.idxmax(),
           "Latest day with a forecast": t[-1]}
    return {k: pd.Timestamp(v) for k, v in out.items()}
