"""
Free data for the latent-state work (Kalman filter on the futures curve, regime-switching models):

  Data/EIA/futures_curve.csv     NYMEX WTI futures contracts 1-4 (CL1..CL4), daily settlements, 1983 .. 2024-04
                                 (EIA stopped publishing them on 2024-04-05)
  Data/EIA/inventories.csv       weekly ending stocks excluding SPR, thousand barrels: US_CRUDE_STOCKS (1982-),
                                 CUSHING_STOCKS (Cushing, Oklahoma, the WTI delivery point; 2004-)
  Data/YAHOO/cl_deferred.csv     deferred WTI contracts still trading (2027-2034 deliveries) from their listing
                                 dates: the long end of the curve for 2018-2026. Yahoo drops expired contracts,
                                 so together with CL=F (front month) this covers the curve after EIA stops.
                                 Series without any price change are dropped (Yahoo placeholders).
  Data/CFTC/cot_wti.csv          weekly Commitments of Traders, disaggregated, futures only, WTI (code 067651):
                                 open interest, managed-money long / short, managed-money and producer net
                                 positions as % of open interest. Positions are as of Tuesday and published on
                                 Friday: use them from the next business day after report date + 3 days.

Timing for any model input: EIA weekly stocks (week ending Friday) are released the next Wednesday; futures
settle at 2:30 pm ET (the same time as the spot assessment).

Every source is free and needs no key: EIA history pages (eia.gov/dnav/pet/hist), CFTC history zips
(cftc.gov/files/dea/history), Yahoo Finance (yfinance).

Usage (from Code/):
    python -m data_collection.fetch_extra_data            # downloads only what is missing
    python -m data_collection.fetch_extra_data --force
"""
from __future__ import annotations

import argparse
import io
import zipfile
from io import StringIO

import numpy as np
import pandas as pd
import requests

from project import load_config, path

EIA_URL = "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s={sid}&f={freq}"
EIA_FUTURES = {"CL1": "RCLC1", "CL2": "RCLC2", "CL3": "RCLC3", "CL4": "RCLC4"}
EIA_STOCKS = {"US_CRUDE_STOCKS": "WCESTUS1", "CUSHING_STOCKS": "W_EPC0_SAX_YCUOK_MBBL"}
CFTC_URL = "https://www.cftc.gov/files/dea/history/{name}.zip"
CFTC_WTI = "067651"
MONTHS = "FGHJKMNQUVXZ"


def _get(url: str) -> bytes:
    r = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0 (research data download)"})
    r.raise_for_status()
    return r.content


def eia_series(sid: str, freq: str, name: str) -> pd.Series:
    """One EIA history page: weekly (Year-Month | End Date, Value x 5) or daily (Week Of | Mon..Fri) layout."""
    t = max(pd.read_html(StringIO(_get(EIA_URL.format(sid=sid, freq=freq)).decode("utf-8", "replace"))), key=len)
    out = {}
    if isinstance(t.columns, pd.MultiIndex):
        for r in t.to_numpy():
            try:
                year = int(str(r[0])[:4])
            except ValueError:
                continue
            for k in range(1, 11, 2):
                if pd.notna(r[k]) and pd.notna(r[k + 1]):
                    mm, dd = str(r[k]).split("/")
                    out[pd.Timestamp(year=year, month=int(mm), day=int(dd))] = float(r[k + 1])
    else:
        for r in t.to_numpy():
            if str(r[0]) == "nan":
                continue
            year, rest = str(r[0]).split(" ", 1)
            start = pd.Timestamp(f"{rest.split(' to ')[0].replace('- ', '-').replace(' ', '')}-{year}")
            for k in range(5):
                if pd.notna(r[k + 1]):
                    out[start + pd.Timedelta(days=k)] = float(r[k + 1])
    s = pd.Series(out, name=name).sort_index()
    if (s.index.dayofweek >= 5).any():
        raise SystemExit(f"{sid}: weekend dates after parsing - the EIA page layout changed")
    return s


def cftc_wti(first_year: int = 2017, last_year: int | None = None) -> pd.DataFrame:
    last_year = last_year or pd.Timestamp.today().year
    names = ["fut_disagg_txt_hist_2006_2016"] + [f"fut_disagg_txt_{y}" for y in range(first_year, last_year + 1)]
    frames = []
    for n in names:
        with zipfile.ZipFile(io.BytesIO(_get(CFTC_URL.format(name=n)))) as zf:
            for member in zf.namelist():
                df = pd.read_csv(zf.open(member), low_memory=False, dtype={"CFTC_Contract_Market_Code": str})
                df.columns = [c.strip() for c in df.columns]
                frames.append(df[df["CFTC_Contract_Market_Code"].str.strip() == CFTC_WTI])
    d = pd.concat(frames)
    d["date"] = pd.to_datetime(d["Report_Date_as_YYYY-MM-DD"])
    d = d.drop_duplicates("date").sort_values("date").set_index("date")
    oi = d["Open_Interest_All"]
    return pd.DataFrame({
        "COT_OI": oi,
        "COT_MM_LONG": d["M_Money_Positions_Long_All"],
        "COT_MM_SHORT": d["M_Money_Positions_Short_All"],
        "COT_MM_NET_PCT_OI": 100 * (d["M_Money_Positions_Long_All"] - d["M_Money_Positions_Short_All"]) / oi,
        "COT_PROD_NET_PCT_OI": 100 * (d["Prod_Merc_Positions_Long_All"] - d["Prod_Merc_Positions_Short_All"]) / oi,
    })


def yahoo_deferred(first_year: int, last_year: int, start: str = "2015-01-01") -> pd.DataFrame:
    import yfinance as yf
    tickers = [f"CL{m}{y % 100:02d}.NYM" for y in range(first_year, first_year + 2) for m in MONTHS]
    tickers += [f"CLZ{y % 100:02d}.NYM" for y in range(first_year + 2, last_year + 1)]
    got = {}
    for t in tickers:
        d = yf.download(t, start=start, progress=False, auto_adjust=False)
        if len(d):
            c = d["Close"]
            s = (c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c).dropna()
            if s.nunique() > 1:                      # Yahoo placeholders repeat one price forever
                got[t.replace(".NYM", "")] = s
    return pd.DataFrame(got)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    data_dir = path(cfg, "processed_dir").parent
    files = {"curve": data_dir / "EIA" / "futures_curve.csv", "stocks": data_dir / "EIA" / "inventories.csv",
             "deferred": path(cfg, "yahoo_dir", "cl_deferred.csv"), "cot": data_dir / "CFTC" / "cot_wti.csv"}
    for f in files.values():
        f.parent.mkdir(parents=True, exist_ok=True)

    def need(k):
        return args.force or not files[k].exists()

    if need("curve"):
        curve = pd.concat([eia_series(sid, "D", n) for n, sid in EIA_FUTURES.items()], axis=1)
        curve.index.name = "date"
        curve.to_csv(files["curve"])
        print(f"futures curve: {len(curve)} days {curve.index.min().date()} .. {curve.index.max().date()}")
    if need("stocks"):
        stocks = pd.concat([eia_series(sid, "W", n) for n, sid in EIA_STOCKS.items()], axis=1)
        stocks.index.name = "week_ending"
        stocks.to_csv(files["stocks"])
        print(f"inventories: {len(stocks)} weeks {stocks.index.min().date()} .. {stocks.index.max().date()}")
    if need("deferred"):
        today = pd.Timestamp.today()
        df = yahoo_deferred(today.year + 1, today.year + 9)
        df.index.name = "date"
        df.to_csv(files["deferred"])
        print(f"deferred contracts: {df.shape[1]} ({', '.join(df.columns)})")
    if need("cot"):
        cot = cftc_wti()
        cot.to_csv(files["cot"])
        print(f"CFTC WTI positioning: {len(cot)} weeks {cot.index.min().date()} .. {cot.index.max().date()}")

    # cross-checks against data the project already has
    curve = pd.read_csv(files["curve"], index_col=0, parse_dates=True)
    front = pd.read_csv(path(cfg, "yahoo_dir", "ohlcv_WTI.csv"), index_col=0, parse_dates=True)["Close"]
    j = pd.concat([curve["CL1"], front], axis=1, join="inner").dropna()
    print(f"check: EIA CL1 vs Yahoo CL=F on {len(j)} days, median |difference| "
          f"{np.median(np.abs(j.iloc[:, 0] - j.iloc[:, 1])):.3f} USD")


if __name__ == "__main__":
    main()
