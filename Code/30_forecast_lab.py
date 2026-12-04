"""
30_forecast_lab.py  -  one pipeline for every candidate forecasting approach

Candidates (model + feature groups + params) are defined in lab_config.yaml; this script never
changes between experiments. Protocol: oilfc/lab/protocol.py. Scoring: oilfc/lab/evaluate.py.
Decisions and results are recorded in EXPERIMENTS.md, methodology in README_research.md.

  python 30_forecast_lab.py data [--refresh]          # download raw data, build the feature store
  python 30_forecast_lab.py run  CAND [CAND ...] [--period val|final] [--seeds 0 1 2] [--force]
  python 30_forecast_lab.py report [--period val|final]

Periods: val = 2012-2022 (selection; rolling annual refits), final = 2023-2026 (EXAMINED before).
Predictions: results/lab/predictions/{period}/{candidate}.csv.gz
Tables:      results/lab/tables/{period}_scores.csv, {period}_by_year.csv
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from oilfc.lab.data import build_store, fetch_raw, load_store
from oilfc.cra_metrics import holm
from oilfc.lab.evaluate import score, yearly
from oilfc.lab.protocol import run_candidate
from oilfc.utils import CODE_DIR, load_config, path

YEARS = {"val": "val_years", "final": "final_years", "early": "early_years"}


def pred_file(cfg, period, name):
    d = path(cfg, "results_dir", "predictions", period)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.csv.gz"


def cmd_data(cfg, args):
    fetch_raw(cfg, refresh=args.refresh)
    t = time.time()
    store = build_store(cfg)
    store.to_csv(path(cfg, "processed_dir", "features.csv"))
    print(f"feature store {store.shape}, {store.index.min().date()} .. {store.index.max().date()}, {time.time() - t:.0f}s")


def preregister(cfg, period):
    """Hash the config and lab code the first time anything is run on a held-out period."""
    import hashlib

    f = path(cfg, "results_dir", "tables") / f"{period}_preregistration.txt"
    if f.exists():
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    files = ["lab_config.yaml", "30_forecast_lab.py"] + [f"oilfc/lab/{m}.py" for m in ("data", "models", "protocol", "evaluate")]
    lines = [f"written {pd.Timestamp.now('UTC').isoformat(timespec='seconds')} before the first {period}-period run"]
    lines += [f"{hashlib.sha256((CODE_DIR / n).read_bytes()).hexdigest()}  {n}" for n in files]
    f.write_text("\n".join(lines) + "\n")


def cmd_run(cfg, args):
    store = load_store(cfg)
    if args.period != "val":
        preregister(cfg, args.period)
    years = cfg["protocol"][YEARS[args.period]]
    for name in args.candidates:
        cand = dict(cfg["candidates"][name])
        if args.seeds:
            cand["seeds"] = args.seeds
        f = pred_file(cfg, args.period, name)
        if f.exists() and not args.force:
            print(f"{name}: exists, skipped (--force to rerun)")
            continue
        t = time.time()
        preds = run_candidate(cfg, store, name, cand, years)
        preds.to_csv(f, index=False)
        print(f"{name}: {len(preds)} forecasts in {time.time() - t:.0f}s -> {f.name}", flush=True)


def cmd_report(cfg, args):
    store = load_store(cfg)
    interp = store.index[store["interp"] == 1]
    files = sorted(path(cfg, "results_dir", "predictions", args.period).glob("*.csv.gz"))
    preds = pd.concat([pd.read_csv(f, parse_dates=["origin", "target_date"]) for f in files], ignore_index=True)
    s, y = score(preds, interp), yearly(preds, interp)
    if args.period != "val":                       # sub-periods, and Holm over the pre-registered family
        fam = [cfg["final"]["primary"]] + cfg["final"]["secondary"]
        subs = {"final": [("2023-2025", [2023, 2024, 2025]), ("2026", [2026])], "early": []}[args.period]
        parts = [s.assign(period=args.period)] + [score(preds[preds.year.isin(y_)], interp).assign(period=lab)
                                                  for lab, y_ in subs]
        s = pd.concat(parts, ignore_index=True)
        for _, g in s[s.candidate.isin(fam)].groupby("period"):
            s.loc[g.index, "CW_p_holm_family"] = holm(g["CW_p"].values)
    tdir = path(cfg, "results_dir", "tables")
    tdir.mkdir(parents=True, exist_ok=True)
    s.to_csv(tdir / f"{args.period}_scores.csv", index=False)
    y.to_csv(tdir / f"{args.period}_by_year.csv", index=False)
    cols = (["period"] if "period" in s else []) + ["candidate", "h", "n", "RMSE", "RMSE_RW", "rel_impr", "seed_rel_min", "seed_rel_max", "R2_OS", "DirAcc",
            "years_better", "years", "CW_p", "CW_p_holm", "DM_p", "decision"] + (["CW_p_holm_family"] if "CW_p_holm_family" in s else [])
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(s[cols].round(4).to_string(index=False))
    print(f"\n{len(s)} candidate x horizon tests in the Holm family")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--refresh", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("candidates", nargs="+")
    r.add_argument("--period", choices=list(YEARS), default="val")
    r.add_argument("--seeds", nargs="+", type=int)
    r.add_argument("--force", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--period", choices=list(YEARS), default="val")
    args = ap.parse_args()
    cfg = load_config(CODE_DIR / "lab_config.yaml")
    {"data": cmd_data, "run": cmd_run, "report": cmd_report}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
