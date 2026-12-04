"""
25_gdelt_fetch.py  -  Daily GDELT news attention and tone for crude oil (GDELT-enhanced GRU)

Queries the GDELT DOC 2.0 API (https://api.gdeltproject.org/api/v2/doc/doc) for one fixed,
pre-declared query (gdelt_config.yaml) and saves every raw response verbatim, so the
experiment can be rebuilt without calling the API again.

  * timelinevolraw : daily count of matching articles + total articles GDELT monitored that day
  * timelinetone   : daily average tone of the matching articles

The API only covers 2017-01-01 onwards and allows one request every 5 seconds. From this
server it throttles far more than that, so each series is fetched in ONE request over the whole
range (the API returns daily values for a multi-year range); a throttled response is retried
after a long pause. data/gdelt/raw/crosscheck_2017/ holds the same query fetched for 2017 alone,
used to check that the full-range request returns the same daily values.

Outputs (kept in the repository, not in temporary storage)
  data/gdelt/raw/{mode}_{start}_{end}.csv   raw API responses, unchanged
  data/gdelt/raw/manifest.json          URL, fetch time, SHA-256 and row count of every file

Usage
  python 25_gdelt_fetch.py              # fetch both series if missing
  python 25_gdelt_fetch.py --refresh    # fetch again (new end date; old files are kept)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import time
import urllib.parse

import requests

from oilfc.utils import CODE_DIR, load_config, path, save_json, load_json

API = "https://api.gdeltproject.org/api/v2/doc/doc"
THROTTLE_MARKER = "Please limit requests"
MODES = ("timelinevolraw", "timelinetone")


def range_url(query: str, mode: str, start: dt.date, end: dt.date) -> str:
    params = {
        "query": query,
        "mode": mode,
        "format": "csv",
        "timelinesmooth": "0",
        "startdatetime": start.strftime("%Y%m%d") + "000000",
        "enddatetime": end.strftime("%Y%m%d") + "235959",
    }
    return API + "?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)


def get(url: str, pause: float, retries: int, backoff: float) -> str:
    for attempt in range(1, retries + 1):
        time.sleep(pause)
        r = requests.get(url, timeout=180, headers={"User-Agent": "research-client"})
        text = r.content.decode("utf-8-sig")
        if r.status_code == 200 and THROTTLE_MARKER not in text and text.startswith("Date,"):
            return text
        print(f"    attempt {attempt}: HTTP {r.status_code}, {text[:80]!r} -> waiting {backoff:.0f}s", flush=True)
        time.sleep(backoff)
    raise RuntimeError(f"GDELT request failed after {retries} attempts: {url}")


def register(raw_dir, manifest: dict, man_file) -> None:
    """Record files placed in raw_dir by hand (fetched from another network) and check them
    against the 2017 responses fetched on this server (crosscheck_2017/)."""
    import pandas as pd

    for f in sorted(raw_dir.glob("timeline*.csv")):
        text = f.read_text(encoding="utf-8-sig")
        if THROTTLE_MARKER in text or not text.startswith("Date,"):
            raise ValueError(f"{f.name} is not a GDELT timeline CSV: {text[:80]!r}")
        if f.name not in manifest["files"]:
            manifest["files"][f.name] = {"url": "fetched outside this server (see README_gdelt.md)",
                                         "registered_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                         "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                                         "rows": text.count("\n") - 1}
        mode = f.name.split("_")[0]
        ref = raw_dir / "crosscheck_2017" / f"{mode}_2017.csv"
        if ref.exists():
            a = pd.read_csv(f, encoding="utf-8-sig").set_index(["Date", "Series"])["Value"]
            b = pd.read_csv(ref, encoding="utf-8-sig").set_index(["Date", "Series"])["Value"]
            common = a.index.intersection(b.index)
            diff = (a.loc[common] - b.loc[common]).abs()
            manifest["files"][f.name]["crosscheck_2017"] = {
                "common_rows": int(len(common)), "rows_only_in_2017_file": int(len(b.index.difference(a.index))),
                "max_abs_diff": float(diff.max()), "rows_differing": int((diff > 1e-9).sum())}
            print(f"{f.name}: 2017 cross-check {manifest['files'][f.name]['crosscheck_2017']}")
    save_json(manifest, man_file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="fetch again up to yesterday")
    ap.add_argument("--register", action="store_true",
                    help="record and cross-check files copied into data/gdelt/raw/ by hand; no API calls")
    args = ap.parse_args()
    cfg = load_config(CODE_DIR / "gdelt_config.yaml")
    g = cfg["gdelt"]
    raw_dir = path(cfg, "gdelt_raw_dir")
    man_file = raw_dir / "manifest.json"
    manifest = load_json(man_file) if man_file.exists() else {"query": g["query"], "files": {}}
    if manifest["query"] != g["query"]:
        raise ValueError("gdelt_config.yaml query differs from the saved data; use a new raw_dir")
    if args.register:
        register(raw_dir, manifest, man_file)
        return

    start = dt.date(g["first_year"], 1, 1)
    end = dt.date.today() - dt.timedelta(days=1)                # only complete days
    for mode in MODES:
        if any(k.startswith(mode + "_") for k in manifest["files"]) and not args.refresh:
            continue
        name = f"{mode}_{start:%Y%m%d}_{end:%Y%m%d}.csv"
        url = range_url(g["query"], mode, start, end)
        print(f"{name}: {url}", flush=True)
        text = get(url, g["pause_seconds"], g["retries"], g["backoff_seconds"])
        (raw_dir / name).write_text(text)
        manifest["files"][name] = {
            "url": url,
            "fetched_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "rows": text.count("\n") - 1,
        }
        save_json(manifest, man_file)                           # save after every file
    print(f"Saved {len(manifest['files'])} files to {raw_dir}", flush=True)


if __name__ == "__main__":
    main()
