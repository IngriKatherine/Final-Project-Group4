"""
Download Google Trends search interest for oil-related topics (data.trends.keywords in config.yaml).

Google Trends gives one series per request, scaled 0-100 to its own maximum, with a granularity set
by the window length: daily below ~270 days, weekly up to 5 years, monthly beyond. 20 years of daily
data would take ~50 requests per keyword and is quickly rate-limited, so this script asks for
overlapping 5-year windows of WEEKLY data (~6 requests per keyword) and chains them: each earlier
window is rescaled by the ratio of the two windows over their overlap (weeks where both are > 0),
then the whole series is rescaled to a maximum of 100.

Use the series as growths (data.inputs.trends: growth, the default). The 0-100 scaling uses the
maximum of the whole sample, future weeks included, so the LEVEL carries information from the
future; a growth log((1 + x[t]) / (1 + x[t-1])) is (up to the +1 and integer rounding) independent
of that scale.

Timing: Google labels a week by its first day (Sunday); the value is complete after Saturday, so
main_model/data.py makes it available from the following Sunday + data.trends.lag_days.

Outputs
  Data/TRENDS/google_trends_weekly.csv     one column per keyword name, index = week start
  Data/TRENDS/raw/{name}.csv               every window as downloaded (window, date, value)
  Data/TRENDS/google_trends_info.json      keywords, windows, chaining ratios, download time

Usage (from Code/):
    python -m data_collection.fetch_google_trends
    python -m data_collection.fetch_google_trends --only TR_OPEC TR_HORMUZ
"""
from __future__ import annotations

import argparse
import datetime as dt
import random
import time

import numpy as np
import pandas as pd

from project import load_config, path, save_json

FIRST_DAY = pd.Timestamp("2004-01-01")       # Google Trends starts in 2004
WINDOW_YEARS, STEP_YEARS = 5, 4               # 1 year of overlap between neighbouring windows


def windows(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Overlapping windows of at most 5 years, built backwards from `end` (newest first)."""
    out, hi = [], end
    while True:
        lo = max(hi - pd.DateOffset(years=WINDOW_YEARS) + pd.Timedelta(days=1), start)
        out.append((lo, hi))
        if lo <= start:
            break
        hi = hi - pd.DateOffset(years=STEP_YEARS)
    last_lo, last_hi = out[-1]
    if (last_hi - last_lo).days < 300:       # too short -> Google would answer daily: widen it
        out[-1] = (last_lo, last_lo + pd.DateOffset(years=WINDOW_YEARS) - pd.Timedelta(days=1))
    return out


def fetch_window(client, term: str, lo: pd.Timestamp, hi: pd.Timestamp, geo: str, retries: int = 6) -> pd.Series:
    from pytrends.exceptions import TooManyRequestsError, ResponseError

    tf = f"{lo:%Y-%m-%d} {hi:%Y-%m-%d}"
    for attempt in range(retries):
        try:
            client.build_payload([term], timeframe=tf, geo=geo)
            d = client.interest_over_time()
            if d.empty:
                return pd.Series(dtype=float)
            s = d[term].astype(float)
            if len(s) > 1 and (s.index[1] - s.index[0]).days != 7:
                raise SystemExit(f"{term} {tf}: expected weekly data, got {(s.index[1] - s.index[0]).days}-day steps")
            return s
        except (TooManyRequestsError, ResponseError) as e:
            wait = 30 * 2 ** attempt + random.uniform(0, 10)
            print(f"    rate-limited ({type(e).__name__}), waiting {wait:.0f}s ...", flush=True)
            time.sleep(wait)
    raise SystemExit(f"{term} {tf}: still rate-limited after {retries} tries - run again later (--only ...)")


def chain(parts: list[pd.Series]) -> tuple[pd.Series, list[float]]:
    """parts newest first. Rescale each older window onto the newer one over their overlap.

    A rarely searched term is 0 in most weeks of its older windows; when an overlap has fewer than 4
    weeks where both windows are > 0 the chain stops there and the series starts later (NaN before;
    build_dataset.trends_levels then holds its first value, i.e. zero growth)."""
    out, ratios = parts[0].copy(), []
    for older in parts[1:]:
        both = out.index.intersection(older.index)
        both = both[(out[both] > 0) & (older[both] > 0)]
        if len(both) < 4:
            print(f"    only {len(both)} usable overlap weeks: series starts {out.index[0].date()}")
            break
        ratio = float(out[both].sum() / older[both].sum())
        ratios.append(ratio)
        older = older * ratio
        out = pd.concat([older[older.index < out.index[0]], out])    # newer window wins on the overlap
    return 100 * out / out.max(), ratios


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", help="keyword names to (re)download; the others are kept")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds between requests")
    args = ap.parse_args()

    from pytrends.request import TrendReq

    cfg = load_config()
    tr = cfg["data"]["trends"]
    keywords: dict = tr["keywords"]
    names = args.only or list(keywords)
    unknown = [n for n in names if n not in keywords]
    if unknown:
        raise SystemExit(f"not in data.trends.keywords: {unknown}")
    start = max(FIRST_DAY, pd.Timestamp(cfg["data"]["start_date"]))
    end = min(pd.Timestamp(cfg["data"]["end_date"]), pd.Timestamp.today().normalize())
    wins = windows(start, end)

    out_file = path(cfg, "trends_dir", "google_trends_weekly.csv")
    info_file = path(cfg, "trends_dir", "google_trends_info.json")
    table = pd.read_csv(out_file, index_col=0, parse_dates=True) if out_file.exists() and args.only else pd.DataFrame()
    client = TrendReq(hl="en-US", tz=0, timeout=(10, 60))
    info = {"geo": tr.get("geo", ""), "windows": [[str(a.date()), str(b.date())] for a, b in wins],
            "downloaded": dt.datetime.now().isoformat(timespec="seconds"), "keywords": {}}

    for name in names:
        term = keywords[name]
        print(f"{name:<16} '{term}'  ({len(wins)} windows)", flush=True)
        parts, raw = [], []
        for lo, hi in wins:
            s = fetch_window(client, term, lo, hi, tr.get("geo", ""))
            raw.append(pd.DataFrame({"window": f"{lo.date()}..{hi.date()}", "date": s.index, "value": s.values}))
            parts.append(s)
            time.sleep(args.pause + random.uniform(0, 1.5))
        parts = [p for p in parts if len(p)]
        series, ratios = chain(parts)
        table = table.drop(columns=name, errors="ignore").join(series.rename(name), how="outer") if len(table) \
            else series.rename(name).to_frame()
        raw_file = path(cfg, "trends_dir", "raw", f"{name}.csv")
        raw_file.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(raw).to_csv(raw_file, index=False)
        info["keywords"][name] = {"term": term, "ratios": ratios, "weeks": int(series.notna().sum()),
                                  "zero_weeks": int((series == 0).sum())}
        print(f"    {series.index[0].date()} .. {series.index[-1].date()}, {int(series.notna().sum())} weeks, "
              f"chaining ratios {np.round(ratios, 3).tolist()}", flush=True)
        table.index.name = "week_start"
        table.sort_index().to_csv(out_file)                         # saved after every keyword
        old = __import__("json").loads(info_file.read_text()) if info_file.exists() and args.only else {}
        save_json({**info, "keywords": {**old.get("keywords", {}), **info["keywords"]}}, info_file)

    print(f"saved {out_file} ({len(table)} weeks, {table.shape[1]} series)")


if __name__ == "__main__":
    main()
