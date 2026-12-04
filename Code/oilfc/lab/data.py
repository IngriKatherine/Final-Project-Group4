"""Raw data and the feature store for the forecasting lab.

Timing (row t = information known at WTI settlement, 14:30 ET, on trading day t)
--------------------------------------------------------------------------------
* WTI-derived features use prices up to and including day t (the forecast's base price).
* Every other daily series is lagged one trading row (Brent is a London assessment, VIX and
  the S&P close at 16:00-16:15 ET, FX noon rates are published weekly by the Fed).
* EIA weekly stocks for the week ending Friday W are released Wednesday W+5 at 10:30 ET
  (Thursday in holiday weeks): attached to W+6, then the 1-row lag.
* Kilian's monthly IGREA for month M is used from the first day of M+3 (published with ~2 months'
  delay). Current vintage only: revisions are a known limitation.
* SF Fed news sentiment: day d is used from d+7 (weekly updates). Revised at every update.
* Decompositions (wavelet, VMD, EMD) are computed at each origin from prices up to day t only:
  the a-trous Haar wavelet is causal by construction; VMD and EMD are re-run on the trailing
  window ending at t, so no future value enters (end effects are part of the method).
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import requests

from ..cra_data import asof_on_calendar
from ..utils import CODE_DIR, import_script, path

EIA_XLS = "https://www.eia.gov/dnav/pet/hist_xls/{sid}.xls"
GAL_PER_BBL = 42.0
DECOMP_WINDOW = 250


# -----------------------------------------------------------------------------
# Download (raw files are kept unchanged; manifest records source and checksum)
# -----------------------------------------------------------------------------
def fetch_raw(cfg: dict, refresh: bool = False) -> None:
    """Download what is missing (everything with refresh=True). Existing series are not re-downloaded,
    so adding a series never silently revises the others."""
    fetch = import_script("01_fetch_data.py")
    d, raw = cfg["data"], path(cfg, "raw_dir")
    end = pd.Timestamp.today().strftime("%Y-%m-%d")
    for kind, fn in (("fred", fetch.fetch_fred), ("yahoo", fetch.fetch_yahoo)):
        f = raw / f"{kind}.csv"
        old = pd.read_csv(f, index_col=0, parse_dates=True) if f.exists() and not refresh else pd.DataFrame()
        todo = {k: v for k, v in d[kind].items() if k not in old.columns}
        if todo:
            new = fn(todo, d["start"], end)
            pd.concat([old, new], axis=1).sort_index().rename_axis("Date").to_csv(f)
    for name, sid in d["eia"].items():
        if (raw / f"{sid}.xls").exists() and not refresh:
            continue
        r = requests.get(EIA_XLS.format(sid=sid), timeout=120)
        r.raise_for_status()
        (raw / f"{sid}.xls").write_bytes(r.content)
        print(f"EIA    {sid:<14} -> {name}")
    manifest = {"fetched_utc": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
                "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(raw.glob("*.*"))
                          if f.name != "manifest.json"}}
    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _eia(cfg, sid) -> pd.Series:
    df = pd.read_excel(path(cfg, "raw_dir", f"{sid}.xls"), sheet_name=1, skiprows=2)
    s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0]))
    return s.dropna().sort_index()


def load_raw(cfg: dict) -> dict:
    raw = path(cfg, "raw_dir")
    fred = pd.read_csv(raw / "fred.csv", index_col=0, parse_dates=True)
    yahoo = pd.read_csv(raw / "yahoo.csv", index_col=0, parse_dates=True)
    eia = {name: _eia(cfg, sid) for name, sid in cfg["data"]["eia"].items()}
    sheet = pd.read_excel(CODE_DIR / cfg["paths"]["sentiment_file"], sheet_name="Data")
    sent = pd.Series(pd.to_numeric(sheet.iloc[:, 1], errors="coerce").values,
                     index=pd.to_datetime(sheet.iloc[:, 0], errors="coerce")).dropna().sort_index()
    return {"fred": fred, "yahoo": yahoo, "eia": eia, "sentiment": sent}


# -----------------------------------------------------------------------------
# Decompositions (trailing window, causal)
# -----------------------------------------------------------------------------
def atrous_haar(lp: pd.Series, levels: int = 5) -> pd.DataFrame:
    """Causal a-trous Haar wavelet (Renaud, Starck & Murtagh 2005): A_j(t) uses t and t - 2^(j-1)."""
    out, a_prev = {}, lp
    for j in range(1, levels + 1):
        a = 0.5 * (a_prev + a_prev.shift(2 ** (j - 1)))
        out[f"wd{j}"] = a_prev - a
        a_prev = a
    out[f"wa{levels}_gap"] = lp - a_prev
    return pd.DataFrame(out)


def _vmd_window(x: np.ndarray) -> np.ndarray:
    from vmdpy import VMD

    x = x - x.mean()
    u, _, omega = VMD(x, 2000.0, 0.0, 5, 0, 1, 1e-7)
    u = u[np.argsort(omega[-1])]                     # low -> high centre frequency
    return np.concatenate([u[:, -1], u[:3, -1] - u[:3, -2]])


def _emd_window(x: np.ndarray) -> np.ndarray:
    from PyEMD import EMD

    x = x - x.mean()
    emd = EMD()
    emd.emd(x, max_imf=6)
    imfs, res = emd.get_imfs_and_residue()
    last = [imfs[k, -1] if k < len(imfs) else 0.0 for k in range(3)]   # highest frequency first
    return np.array(last + [x[-1] - res[-1]])


def windowed(lp: pd.Series, fn, cols, start: str, workers: int = 4) -> pd.DataFrame:
    v = lp.values
    idx = np.flatnonzero((lp.index >= pd.Timestamp(start)) & (np.arange(len(v)) >= DECOMP_WINDOW - 1))
    wins = [v[i - DECOMP_WINDOW + 1: i + 1] for i in idx]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(fn, wins, chunksize=64))
    return pd.DataFrame(np.vstack(res), index=lp.index[idx], columns=cols).reindex(lp.index)


# -----------------------------------------------------------------------------
# Feature store
# -----------------------------------------------------------------------------
def build_store(cfg: dict, raw: dict | None = None, decompositions: bool = True) -> pd.DataFrame:
    raw = load_raw(cfg) if raw is None else raw
    tm = cfg["timing"]
    fred, yahoo = raw["fred"], raw["yahoo"]
    wti = fred["WTI"].dropna()
    cal = wti.index
    interp = (wti <= 0)
    wti = wti.mask(interp).interpolate(method="time")
    lp = np.log(wti)
    st = tm["staleness_rows"]
    on_cal = lambda s, limit=st: asof_on_calendar(s.dropna(), cal, limit)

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

    # --- other daily series: same-day values, then lagged one row ---
    m = pd.DataFrame(index=cal)
    g = {c: on_cal(fred[c]) for c in ("BRENT", "HEATOIL", "GASOLINE", "UST10Y", "TB3M", "CAD", "NOK")}
    y = {c: on_cal(yahoo[c]) for c in ("DXY", "VIX", "SP500", "XLE")}
    m["brent_wti"] = np.log(g["BRENT"]) - lp
    m["crack_ho"] = np.log(GAL_PER_BBL * g["HEATOIL"]) - lp
    m["crack_gas"] = np.log(GAL_PER_BBL * g["GASOLINE"]) - lp
    for c in ("DXY", "SP500", "XLE"):
        m[f"r_{c.lower()}"] = np.log(y[c]).diff()
    m["d_vix"], m["log_vix"] = y["VIX"].diff(), np.log(y["VIX"])
    m["d_ust10y"] = g["UST10Y"].diff()
    m["term_spread"] = g["UST10Y"] - g["TB3M"]
    m["r_cad"], m["r_nok"] = np.log(g["CAD"]).diff(), np.log(g["NOK"]).diff()
    # futures curve (EIA, ends 2024-04-05 -> missing afterwards)
    cl = {k: on_cal(raw["eia"][k]) for k in ("CL1", "CL2", "CL4")}
    m["slope12"] = np.log(cl["CL2"]) - np.log(cl["CL1"])
    m["slope14"] = np.log(cl["CL4"]) - np.log(cl["CL1"])
    m["d_slope14_5"] = m["slope14"] - m["slope14"].shift(5)
    m["basis_spot"] = np.log(cl["CL1"]) - lp
    m["basis_y"] = np.log(on_cal(yahoo["CL1Y"].where(yahoo["CL1Y"] > 0))) - lp   # Yahoo CL=F, to 2026
    m["basis_y_ma5"] = m["basis_y"].rolling(5, min_periods=3).mean()           # damps roll-date noise
    # weekly stocks
    s = np.log(raw["eia"]["STOCKS"])
    wk, yr = s.index.isocalendar().week.values.astype(int), s.index.year.values
    ds = s.diff()
    gap, surprise = np.full(len(s), np.nan), np.full(len(s), np.nan)
    for i in range(len(s)):
        past = (wk == wk[i]) & (yr < yr[i]) & (yr >= yr[i] - 5)
        if past.sum() == 5:
            gap[i] = s.iloc[i] - s.values[past].mean()
            surprise[i] = ds.iloc[i] - np.nanmean(ds.values[past])
    weekly = pd.DataFrame({"inv_chg4": s.diff(4).values, "inv_gap": gap, "inv_surprise": surprise}, index=s.index)
    weekly.index = weekly.index + pd.Timedelta(days=tm["stocks_usable_after_days"])
    for c in weekly:
        m[c] = on_cal(weekly[c])
    # monthly IGREA
    ig = fred["IGREA"].dropna()
    ig.index = ig.index + pd.DateOffset(months=tm["igrea_usable_after_months"])
    m["igrea"] = on_cal(ig, limit=70)
    # sentiment
    se = raw["sentiment"].copy()
    se.index = se.index + pd.Timedelta(days=tm["sentiment_lag_days"])
    m["news_sent"] = on_cal(se)
    m["d_news_sent5"] = m["news_sent"] - m["news_sent"].shift(5)
    f = f.join(m.shift(tm["market_lag_rows"]))

    # --- decompositions of log WTI (trailing, causal) ---
    f = f.join(atrous_haar(lp))
    if decompositions:
        start = str(int(cfg["protocol"]["train_start"][:4]) - 1) + "-01-01"
        f = f.join(windowed(lp, _vmd_window, [f"vmd{k}" for k in range(1, 6)] + [f"dvmd{k}" for k in range(1, 4)], start))
        f = f.join(windowed(lp, _emd_window, ["emd1", "emd2", "emd3", "emd_res_gap"], start))
    return f


def load_store(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(path(cfg, "processed_dir", "features.csv"), index_col=0, parse_dates=True)
