"""
Merge every input of the main model into one daily table.

  Data/FRED/fred.csv + Data/YAHOO/yahoo.csv          market series (long memory)
  Data/processed/satellite_features.csv              Hormuz supply from satellite images (short memory)
  Data/satellite/series/portwatch_hormuz_daily.csv   AIS tanker flow (short memory)
      -> Data/processed/levels.csv  (business days, one column per series)

Cleaning: business-day calendar, forward-fill gaps of up to 5 days (holidays), WTI's negative
print of 2020-04-20 handled by data.negative_price_policy, rows before every market series
exists dropped. The supply series start in 2023 (satellite) and 2019 (AIS): before that they
are held at their first value and HZ_SAT_AVAILABLE = 0, so the network knows they are not observed.

Usage (from Code/):
    python -m data_collection.build_dataset
"""
from __future__ import annotations

import pandas as pd

from project import load_config, path, save_json

SAT_COLUMNS = ["HZ_SAT_FLOW_MBD", "HZ_SAT_ANCHOR_MBBL", "HZ_SAT_LARGE_N", "HZ_OBS_AGE_D"]
AIS_COLUMN = "HZ_AIS_FLOW_MBD"


def market_levels(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    fred = pd.read_csv(path(cfg, "fred_dir", "fred.csv"), index_col=0, parse_dates=True)
    yahoo = pd.read_csv(path(cfg, "yahoo_dir", "yahoo.csv"), index_col=0, parse_dates=True)
    wanted = list(d["fred_series"]) + list(d["yahoo_tickers"])
    df = pd.concat([fred, yahoo], axis=1, sort=True)
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise SystemExit(f"Not in the raw files: {missing}. Run data_collection.fetch_market_data first.")
    df = df[wanted].asfreq("B").ffill(limit=5)

    for col in ("WTI", "BRENT"):
        bad = df[col] < d["min_price"]
        if bad.any():
            print(f"{col}: {int(bad.sum())} value(s) below {d['min_price']} -> {d['negative_price_policy']}")
            policy = d["negative_price_policy"]
            if policy == "interpolate":
                df[col] = df[col].mask(bad).interpolate(method="time")
            elif policy == "clip":
                df.loc[bad, col] = d["min_price"]
            elif policy == "drop":
                df = df.loc[~bad]
    return df.dropna()


def supply_levels(cfg: dict, index: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    d = cfg["data"]
    sat_file, pw_file = path(cfg, "satellite_features"), path(cfg, "portwatch_daily")
    for f in (sat_file, pw_file):
        if not f.exists():
            raise SystemExit(f"{f} not found - run input_models/satellite/s07_calibrate_and_export.py first")

    sat = pd.read_csv(sat_file, index_col=0, parse_dates=True)
    out = pd.DataFrame(index=index)
    for c in SAT_COLUMNS:
        s = sat[c].dropna()
        out[c] = s.reindex(index.union(s.index)).ffill().reindex(index)

    pw = pd.read_csv(pw_file, parse_dates=["date"]).set_index("date")["capacity_tanker"].asfreq("D")
    ais = (pw * d["barrels_per_tonne"] / 1e6).rolling("7D", min_periods=3).mean().shift(d["ais_lag_days"])
    out[AIS_COLUMN] = ais.reindex(index.union(ais.index)).ffill().reindex(index)

    first = {c: out[c].first_valid_index() for c in out.columns}
    out["HZ_SAT_AVAILABLE"] = (index >= first["HZ_SAT_FLOW_MBD"]).astype(float)
    out = out.bfill().ffill()                    # before a series starts: hold its first value
    return out, first


def main():
    cfg = load_config()
    levels = market_levels(cfg)
    supply, first = supply_levels(cfg, levels.index)
    levels = levels.join(supply)
    levels.index.name = "Date"
    levels.to_csv(path(cfg, "processed_dir", "levels.csv"))

    info = {"rows": len(levels), "start": str(levels.index[0].date()), "end": str(levels.index[-1].date()),
            "columns": list(levels.columns),
            "supply_first_observed": {k: str(v.date()) if v is not None else None for k, v in first.items()}}
    save_json(info, path(cfg, "processed_dir", "levels_info.json"))
    print(f"levels.csv: {info['rows']} rows, {info['start']} .. {info['end']}, {len(levels.columns)} columns")
    print("supply first observed:", info["supply_first_observed"])


if __name__ == "__main__":
    main()
