"""
Download the market data.

  FRED series   -> Data/FRED/fred.csv          (public CSV endpoint, no API key)
  Yahoo tickers -> Data/YAHOO/yahoo.csv        (adjusted close, yfinance)
  WTI futures   -> Data/YAHOO/ohlcv_WTI.csv    (Open/High/Low/Close/Volume, for the chart images)

Usage (from Code/):
    python -m data_collection.fetch_market_data
"""
from __future__ import annotations

import datetime as dt
import io

import pandas as pd
import requests

from project import load_config, path, save_json

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


def fetch_fred(series: dict[str, str], start: str, end: str) -> pd.DataFrame:
    frames = []
    for name, sid in series.items():
        print(f"FRED   {sid:<14} -> {name}")
        r = requests.get(FRED_CSV.format(sid=sid), timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = ["Date", name]
        df["Date"] = pd.to_datetime(df["Date"])
        df[name] = pd.to_numeric(df[name], errors="coerce")      # FRED writes "." for missing
        frames.append(df.set_index("Date"))
    return pd.concat(frames, axis=1).sort_index().loc[start:end]


def fetch_yahoo(tickers: dict[str, str], start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    frames = []
    for name, tk in tickers.items():
        print(f"Yahoo  {tk:<14} -> {name}")
        df = yf.download(tk, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            print(f"   WARNING: no data for {tk}")
            continue
        close = df["Close"]
        if isinstance(close, pd.DataFrame):                      # newer yfinance: MultiIndex
            close = close.iloc[:, 0]
        frames.append(close.rename(name))
    out = pd.concat(frames, axis=1).sort_index()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out.index.name = "Date"
    return out


def fetch_ohlcv(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Raw exchange prices (auto_adjust=False): futures need no adjustment."""
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    return df.sort_index()


def coverage(df: pd.DataFrame) -> dict:
    return {c: {"first": str(df[c].first_valid_index().date()),
                "last": str(df[c].last_valid_index().date()),
                "n_obs": int(df[c].notna().sum())} for c in df.columns}


def main():
    cfg = load_config()
    d = cfg["data"]
    start, end = d["start_date"], d["end_date"]

    fred = fetch_fred(d["fred_series"], start, end)
    fred.to_csv(path(cfg, "fred_dir", "fred.csv"))

    yahoo = fetch_yahoo(d["yahoo_tickers"], start, end)
    yahoo.to_csv(path(cfg, "yahoo_dir", "yahoo.csv"))

    print(f"OHLCV  {d['ohlcv_ticker']:<14} -> ohlcv_WTI.csv")
    ohlcv = fetch_ohlcv(d["ohlcv_ticker"], start, end)
    ohlcv.to_csv(path(cfg, "yahoo_dir", "ohlcv_WTI.csv"))

    for key, df, extra in (("fred_dir", fred, {}), ("yahoo_dir", yahoo, {"ohlcv_WTI": coverage(ohlcv[["Close"]])})):
        save_json({"downloaded_at": dt.datetime.now().isoformat(timespec="seconds"),
                   "start": start, "end": end, "coverage": {**coverage(df), **extra}},
                  path(cfg, key, "download_log.json"))
    print(f"Saved FRED {fred.shape}, Yahoo {yahoo.shape}, OHLCV {ohlcv.shape}")


if __name__ == "__main__":
    main()
