"""
30_forecast_lab.py  -  one pipeline for every candidate forecasting approach

Candidates (model + feature groups + params) are defined in lab_config.yaml; this script never
changes between experiments. Protocol: oilfc/lab/protocol.py. Scoring: oilfc/lab/evaluate.py.
Decisions and results are recorded in EXPERIMENTS.md, methodology in README_research.md.

  python 30_forecast_lab.py data [--refresh]          # download raw data, build the feature store
  python 30_forecast_lab.py run  CAND [CAND ...] [--period val|final|early|pre] [--seeds 0 1 2] [--force] [--save-models]
  python 30_forecast_lab.py report [--period val|final|early|pre]

Periods: val = 2012-2022 (selection; rolling annual refits); final = 2023-2026 (EXAMINED before);
early = 2004-2011 and pre = 1990-1999 (held out; run once for a pre-registered family).
Predictions: results/lab/predictions/{period}/{candidate}.csv.gz
Checkpoints: results/lab/checkpoints/{period}/{candidate}/{year}_s{seed}.pt (--save-models)
Tables:      results/lab/tables/{period}_scores.csv, {period}_by_year.csv, {period}_vs_reference.csv
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from oilfc.lab.data import build_store, fetch_raw, load_store
from oilfc.cra_metrics import holm
from oilfc.lab.evaluate import decide_vs_reference, score, seed_average, yearly
from oilfc.lab.protocol import run_candidate
from oilfc.utils import CODE_DIR, load_config, path

YEARS = {"val": "val_years", "final": "final_years", "early": "early_years", "pre": "pre_years"}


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


def combine(cfg, period, name, cand):
    """Equal-weight average of the members' log-return forecasts; nothing is fitted. The seeds of a
    multi-seed (neural) member are kept, so the per-seed robustness check applies to the combination."""
    keys = ["year", "h", "origin", "target_date", "base_price", "true_price"]
    out = None
    for m in cand["members"]:
        d = pd.read_csv(pred_file(cfg, period, m))
        d = d[keys + ["seed", "pred"]] if d.seed.nunique() > 1 else seed_average(d)[keys + ["pred"]]
        out = d if out is None else out.merge(d, on=keys, suffixes=("", "_m"))
        if "pred_m" in out:
            out["pred"] = out["pred"] + out.pop("pred_m")
    out["pred"] /= len(cand["members"])
    out["seed"] = out["seed"] if "seed" in out else 0
    return out.assign(candidate=name)[["candidate", "seed"] + keys + ["pred"]]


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
        ckpt = path(cfg, "results_dir", "checkpoints", args.period, name) if args.save_models else None
        preds = combine(cfg, args.period, name, cand) if cand["model"] == "combo" else \
            run_candidate(cfg, store, name, cand, years, period=args.period, save_dir=ckpt)
        preds.to_csv(f, index=False)
        print(f"{name}: {len(preds)} forecasts in {time.time() - t:.0f}s -> {f.name}", flush=True)


def cmd_report(cfg, args):
    store = load_store(cfg)
    interp = store.index[store["interp"] == 1]
    files = sorted(path(cfg, "results_dir", "predictions", args.period).glob("*.csv.gz"))
    preds = pd.concat([pd.read_csv(f, parse_dates=["origin", "target_date"]) for f in files], ignore_index=True)
    ref = cfg["final"]["primary"]
    s, y = score(preds, interp, ref), yearly(preds, interp)
    multi = preds.groupby("candidate").seed.nunique()
    per_seed = preds[preds.candidate.isin(multi[multi > 1].index)]
    seed_s = score(pd.concat([per_seed.assign(candidate=per_seed.candidate + "#" + per_seed.seed.astype(str)),
                              preds[preds.candidate == ref]]), interp, ref) if len(per_seed) else None
    vs = decide_vs_reference(s, seed_s)
    if args.period != "val":                       # sub-periods, and Holm over the pre-registered family
        fam = [cfg["final"]["primary"]] + cfg["final"]["secondary"]
        subs = {"final": [("2023-2025", [2023, 2024, 2025]), ("2026", [2026])]}.get(args.period, [])
        parts = [s.assign(period=args.period)] + [score(preds[preds.year.isin(y_)], interp, ref).assign(period=lab)
                                                  for lab, y_ in subs]
        s = pd.concat(parts, ignore_index=True)
        for _, g in s[s.candidate.isin(fam)].groupby("period"):
            s.loc[g.index, "CW_p_holm_family"] = holm(g["CW_p"].values)
    tdir = path(cfg, "results_dir", "tables")
    tdir.mkdir(parents=True, exist_ok=True)
    s.to_csv(tdir / f"{args.period}_scores.csv", index=False)
    y.to_csv(tdir / f"{args.period}_by_year.csv", index=False)
    vs.to_csv(tdir / f"{args.period}_vs_reference.csv", index=False)
    cols = (["period"] if "period" in s else []) + ["candidate", "h", "n", "RMSE", "RMSE_RW", "rel_impr", "seed_rel_min", "seed_rel_max", "R2_OS", "DirAcc",
            "years_better", "years", "CW_p", "CW_p_holm", "DM_p", "delta_ref", "years_better_ref", "DM_ref_p", "decision"] + (["CW_p_holm_family"] if "CW_p_holm_family" in s else [])
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(s[cols].round(4).to_string(index=False))
    print(f"\n{len(s)} candidate x horizon tests in the Holm family")
    print(f"\nVersus the reference {ref} (delta in percentage points; rule in EXPERIMENTS.md, Phase B):")
    print(vs.round(3).to_string(index=False))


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
    r.add_argument("--save-models", action="store_true", help="save one checkpoint per refit year and seed")
    p = sub.add_parser("report")
    p.add_argument("--period", choices=list(YEARS), default="val")
    args = ap.parse_args()
    cfg = load_config(CODE_DIR / "lab_config.yaml")
    {"data": cmd_data, "run": cmd_run, "report": cmd_report}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
