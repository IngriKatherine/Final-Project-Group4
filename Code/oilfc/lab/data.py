"""Raw data and the feature store for the forecasting lab.

Timing (row t = information known at WTI settlement, 14:30 ET, on trading day t)
--------------------------------------------------------------------------------
* WTI-derived features use spot prices up to and including day t (the forecast's base price).
* Futures prices (EIA contracts 1-4, Yahoo CL=F) are lagged one trading row, so row t uses the
  settlement of day t-1. Yahoo's CL=F close matches EIA's contract-1 settlement (basis correlation
  0.997 over 2000-2024), and continues after EIA stopped publishing futures in April 2024.
* A value older than `staleness_rows` trading rows is treated as missing (contracts 2-4 after 2024-04).
* News (Phase C) is aligned by publication time in oilfc/lab/news.py: a document dated d first reaches the
  first trading row dated after d.
* Before Yahoo's CL=F starts (2000-08), only the EIA basis (`basis_spot`) exists; the 1990-1999 period
  maps `basis_y*` features to their `basis_spot*` twins (lab_config.yaml, protocol.periods).
Features of rejected candidates (market factors, inventories, IGREA, news sentiment, wavelet, VMD,
EMD; Phase B maturity-adjusted and asymmetric basis) were removed after testing; they are in Git
history (EXPERIMENTS.md gives the commits).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import requests

from ..cra_data import asof_on_calendar
from ..utils import import_script, path
from .news import headlines_daily, twip_daily

EIA_XLS = "https://www.eia.gov/dnav/pet/hist_xls/{sid}.xls"


# -----------------------------------------------------------------------------
# Download (raw files are kept unchanged; manifest records checksums)
# -----------------------------------------------------------------------------
def fetch_raw(cfg: dict, refresh: bool = False) -> None:
    """Download what is missing (everything with refresh=True). Existing series are not re-downloaded,
    so adding a series never silently revises the others."""
    fetch = import_script("01_fetch_data.py")
    d, raw = cfg["data"], path(cfg, "raw_dir")
    end = pd.Timestamp.today().strftime("%Y-%m-%d")
    downloaded = False
    for kind, fn in (("fred", fetch.fetch_fred), ("yahoo", fetch.fetch_yahoo)):
        f = raw / f"{kind}.csv"
        old = pd.read_csv(f, index_col=0, parse_dates=True) if f.exists() and not refresh else pd.DataFrame()
        todo = {k: v for k, v in d[kind].items() if k not in old.columns}
        changed = bool(todo)
        if todo:
            new = fn(todo, d["start"], end)
            old = pd.concat([old, new], axis=1).sort_index()
        # history extension (data.start moved earlier): prepend older values only, and only if the
        # new download agrees with every stored value on the overlap (no silent revision)
        short = {k: v for k, v in d[kind].items() if k not in todo and k in old.columns
                 and old[k].first_valid_index() > pd.Timestamp(d["start"]) + pd.Timedelta(days=10)}
        if short:
            new = fn(short, d["start"], end)
            for k in short:
                first = old[k].first_valid_index()
                ov = pd.concat([old[k], new[k]], axis=1, keys=["old", "new"]).dropna()
                if not np.allclose(ov["old"], ov["new"], rtol=0, atol=1e-9):
                    raise ValueError(f"{k}: new download revises stored values; history not extended")
                ext = new[k].loc[:first - pd.Timedelta(days=1)].dropna()
                if len(ext):
                    old = old.reindex(old.index.union(ext.index))
                    old.loc[ext.index, k] = ext
                    print(f"{k}: history extended to {ext.index.min().date()} (overlap of {len(ov)} days identical)")
                    changed = True
        if changed:                                   # rewrite only when rows or series were added
            old.sort_index().rename_axis("Date").to_csv(f)
            downloaded = True
    for name, sid in d["eia"].items():
        if (raw / f"{sid}.xls").exists() and not refresh:
            continue
        r = requests.get(EIA_XLS.format(sid=sid), timeout=120)
        r.raise_for_status()
        (raw / f"{sid}.xls").write_bytes(r.content)
        print(f"EIA    {sid:<14} -> {name}")
        downloaded = True
    if not downloaded:
        return
    manifest = {"fetched_utc": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
                "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(raw.glob("*.*"))
                          if f.name != "manifest.json"}}
    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _eia(cfg, sid) -> pd.Series:
    df = pd.read_excel(path(cfg, "raw_dir", f"{sid}.xls"), sheet_name=1, skiprows=2)
    s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0]))
    return s.dropna().sort_index()


NEWS_DOCS = {"twip": "news_twip.csv.gz", "fnspid": "news_fnspid.csv.gz"}   # scored documents (processed_dir)


def load_raw(cfg: dict) -> dict:
    raw = path(cfg, "raw_dir")
    news = {k: pd.read_csv(path(cfg, "processed_dir", f)) for k, f in NEWS_DOCS.items()
            if path(cfg, "processed_dir", f).exists()}
    return {"fred": pd.read_csv(raw / "fred.csv", index_col=0, parse_dates=True),
            "yahoo": pd.read_csv(raw / "yahoo.csv", index_col=0, parse_dates=True),
            "eia": {name: _eia(cfg, sid) for name, sid in cfg["data"]["eia"].items()},
            "news": news}


# -----------------------------------------------------------------------------
# Feature store
# -----------------------------------------------------------------------------
def build_store(cfg: dict, raw: dict | None = None) -> pd.DataFrame:
    raw = load_raw(cfg) if raw is None else raw
    tm = cfg["timing"]
    wti = raw["fred"]["WTI"].dropna()
    cal = wti.index
    interp = wti <= 0                                              # 2020-04-20
    wti = wti.mask(interp).interpolate(method="time")
    lp = np.log(wti)
    on_cal = lambda s: asof_on_calendar(s.dropna(), cal, tm["staleness_rows"])

    f = pd.DataFrame(index=cal)
    f["WTI"], f["interp"] = wti, interp.astype(int)
    # --- WTI-derived (known at t) ---
    r = lp.diff()
    f["r1"] = r
    for k in (5, 20):
        f[f"r{k}"] = lp - lp.shift(k)
    for k in (60, 120, 250):
        f[f"mom{k}"] = lp - lp.shift(k)
    f["rv20"] = np.log(r.rolling(20).std())
    f["rv60"] = np.log(r.rolling(60).std())
    f["z_ma50"] = lp - lp.rolling(50).mean()
    f["dd250"] = lp - lp.rolling(250).max()

    # --- futures: same-day values, then lagged one row ---
    m = pd.DataFrame(index=cal)
    cl = {k: on_cal(raw["eia"][k]) for k in ("CL1", "CL2", "CL4")}
    m["slope12"] = np.log(cl["CL2"]) - np.log(cl["CL1"])
    m["slope14"] = np.log(cl["CL4"]) - np.log(cl["CL1"])
    m["d_slope14_5"] = m["slope14"] - m["slope14"].shift(5)
    m["basis_spot"] = np.log(cl["CL1"]) - lp
    y = raw["yahoo"]["CL1Y"]
    m["basis_y"] = np.log(on_cal(y.where(y > 0))) - lp                    # front futures vs spot
    m["basis_y_ma5"] = m["basis_y"].rolling(5, min_periods=3).mean()     # damps roll-date noise
    m["basis_spot_ma5"] = m["basis_spot"].rolling(5, min_periods=3).mean()   # EIA twin (1990-1999 period)
    f = f.join(m.shift(tm["market_lag_rows"]))
    # --- news (Phase C): aligned by publication time in oilfc/lab/news.py, no extra lag needed ---
    news = raw.get("news", {})
    if "twip" in news:
        f = f.join(twip_daily(news["twip"], cal, tm["staleness_rows"]))
    if "fnspid" in news:
        f = f.join(headlines_daily(news["fnspid"], cal, cfg["news"]["window"], "fn", cfg["news"]["fnspid_start"]))
    return f


def load_store(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(path(cfg, "processed_dir", "features.csv"), index_col=0, parse_dates=True)
