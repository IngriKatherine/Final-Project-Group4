"""
f00_data.py  -  Data for the final model: prices to 2026 + Hormuz supply inputs

1. Download the same FRED / Yahoo series and WTI futures OHLCV as 01_fetch_data.py, but up to
   data.end_date in config_final.yaml (2026), into FINAL MODEL/data/raw.
2. Clean them exactly like 02_preprocess.py -> FINAL MODEL/data/processed/levels.csv.
3. Add the Strait of Hormuz supply inputs:
     HZ_SAT_FLOW_MBD, HZ_SAT_ANCHOR_MBBL, HZ_SAT_LARGE_N, HZ_OBS_AGE_D   satellite (s07), from 2023
     HZ_AIS_FLOW_MBD   PortWatch AIS tanker flow, 7-day mean, published ais_lag_days late, from 2019
   All are causal (s07 only uses images taken on or before each day). Before a series starts it
   is held at its first value, so in differences the models see "no change in supply"; the
   information is concentrated where it exists, in 2023-2026.

../data and ../results are not touched. Run on the machine that has the satellite outputs.

Usage
    python f00_data.py                 # download + clean + supply
    python f00_data.py --skip-download # rebuild from the raw files already in data/raw
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import FINAL_DIR, SUPPLY_COLUMNS, load_cfgs

from oilfc.utils import import_script, override, path, save_json  # noqa: E402


def download(cfg):
    fetch = import_script("01_fetch_data.py")
    d = cfg["data"]
    start, end = d["start_date"], d["end_date"]
    print(f"Downloading {start} .. {end} into {path(cfg, 'raw_dir')}")
    fetch.fetch_fred(d["fred_series"], start, end).to_csv(path(cfg, "raw_dir", "fred.csv"))
    fetch.fetch_yahoo(d["yahoo_tickers"], start, end).to_csv(path(cfg, "raw_dir", "yahoo.csv"))
    for name, tk in d.get("ohlcv_tickers", {}).items():
        fetch.fetch_ohlcv(tk, start, end).to_csv(path(cfg, "raw_dir", f"ohlcv_{name}.csv"))
        print(f"OHLCV {tk} -> ohlcv_{name}.csv")


def supply_inputs(fcfg, index: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.Series]:
    d = fcfg["data"]
    sat_file, pw_file = FINAL_DIR / d["satellite_features"], FINAL_DIR / d["portwatch_daily"]
    for f in (sat_file, pw_file):
        if not f.exists():
            raise SystemExit(f"{f} not found - run satellite/s07_calibrate_and_export.py first (on the GPU machine)")
    sat = pd.read_csv(sat_file, index_col=0, parse_dates=True)
    out = pd.DataFrame(index=index)
    for c in [c for c in SUPPLY_COLUMNS if c != "HZ_AIS_FLOW_MBD"]:
        s = sat[c].dropna()
        out[c] = s.reindex(index.union(s.index)).ffill().reindex(index)
    # AIS from PortWatch's full daily history (s07's export only covers the satellite years)
    pw = pd.read_csv(pw_file, parse_dates=["date"]).set_index("date")["capacity_tanker"].asfreq("D")
    ais = (pw * d["barrels_per_tonne"] / 1e6).rolling("7D", min_periods=3).mean().shift(d["ais_lag_days"])
    out["HZ_AIS_FLOW_MBD"] = ais.reindex(index.union(ais.index)).ffill().reindex(index)
    first = out.apply(lambda s: s.first_valid_index())
    out = out.bfill().ffill()            # before the first observation: hold the first value
    return out, first


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    cfg, fcfg = load_cfgs()
    if not args.skip_download:
        download(cfg)

    # 02_preprocess.py with its report tables/figure redirected here, so ../results stays as it is
    prep = import_script("02_preprocess.py")
    for sub in ("tables", "figures"):
        (FINAL_DIR / "results" / "data_checks" / sub).mkdir(parents=True, exist_ok=True)
    levels = prep.main(override(cfg, **{"paths.results_dir": f"{FINAL_DIR.name}/results/data_checks"}))

    supply, first = supply_inputs(fcfg, levels.index)
    levels = levels.join(supply)
    levels.to_csv(path(cfg, "processed_dir", "levels.csv"))
    info = {"rows": len(levels), "start": str(levels.index[0].date()), "end": str(levels.index[-1].date()),
            "columns": list(levels.columns),
            "supply_first_observed": {k: str(v.date()) if v is not None else None for k, v in first.items()}}
    save_json(info, FINAL_DIR / "data" / "processed" / "levels_info.json")
    print(f"levels.csv: {len(levels)} rows {info['start']} .. {info['end']}, {len(levels.columns)} columns")
    print("supply series first observed:", info["supply_first_observed"])
    print(levels[SUPPLY_COLUMNS].loc["2026"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
