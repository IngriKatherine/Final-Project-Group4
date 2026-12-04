"""
30_forecast_lab.py  -  one pipeline for every candidate forecasting approach

Candidates (model + feature groups + params) are defined in lab_config.yaml; this script never
changes between experiments. Protocol: oilfc/lab/protocol.py. Scoring: oilfc/lab/evaluate.py.
Decisions and results are recorded in EXPERIMENTS.md, methodology in README_research.md.

  python 30_forecast_lab.py data [--refresh]          # download raw data, build the feature store
  python 30_forecast_lab.py run  CAND [CAND ...] [--period val|final|early|pre] [--seeds 0 1 2] [--force] [--save-models]
  python 30_forecast_lab.py report [--period val|final|early|pre]
  python 30_forecast_lab.py horizons                  # extension: predictability at 5/21/63 trading days
  python 30_forecast_lab.py forecast [--as-of DATE]   # frozen forward test: log forecasts from the latest origin
  python 30_forecast_lab.py live-score                # score logged forecasts whose targets have been observed

Periods: val = 2012-2022 (selection; rolling annual refits); final = 2023-2026 (EXAMINED before);
early = 2004-2011 and pre = 1990-1999 (held out; run once for a pre-registered family).
Predictions: results/lab/predictions/{period}/{candidate}.csv.gz
Checkpoints: results/lab/checkpoints/{period}/{candidate}/{year}_s{seed}.pt (--save-models)
Tables:      results/lab/tables/{period}_scores.csv, {period}_by_year.csv, val_vs_reference.csv
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from oilfc.lab.data import build_store, fetch_raw, load_store
from oilfc.cra_metrics import holm
from oilfc.lab.evaluate import decide_vs_reference, score, yearly
from oilfc.lab.protocol import run_candidate
from oilfc.utils import CODE_DIR, load_config, path

YEARS = {"val": "val_years", "final": "final_years", "early": "early_years", "pre": "pre_years"}
SELECTION = ("val",)                           # periods where the decision rule applies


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
    if args.period not in SELECTION:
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
        preds = run_candidate(cfg, store, name, cand, years, period=args.period, save_dir=ckpt)
        preds.to_csv(f, index=False)
        print(f"{name}: {len(preds)} forecasts in {time.time() - t:.0f}s -> {f.name}", flush=True)


def versus(preds, interp, ref):
    """Decision table vs `ref` (EXPERIMENTS.md rule), including the per-seed condition for neural models."""
    multi = preds.groupby("candidate").seed.nunique()
    per_seed = preds[preds.candidate.isin(multi[multi > 1].index) & (preds.candidate != ref)]
    seed_s = score(pd.concat([per_seed.assign(candidate=per_seed.candidate + "#" + per_seed.seed.astype(str)),
                              preds[preds.candidate == ref]]), interp, ref) if len(per_seed) else None
    return decide_vs_reference(score(preds, interp, ref), seed_s)


def cmd_report(cfg, args):
    store = load_store(cfg)
    interp = store.index[store["interp"] == 1]
    files = sorted(path(cfg, "results_dir", "predictions", args.period).glob("*.csv.gz"))
    preds = pd.concat([pd.read_csv(f, parse_dates=["origin", "target_date"]) for f in files], ignore_index=True)
    ref = cfg["final"]["primary"]
    s, y = score(preds, interp, ref), yearly(preds, interp)
    vs = versus(preds, interp, ref)
    if args.period in SELECTION:                   # also vs each candidate's parent, and vs the team LSTM
        rows = []
        for c, cand in cfg["candidates"].items():
            par = cand.get("parent")
            if par and {c, par} <= set(preds.candidate):
                d = versus(preds[preds.candidate.isin([c, par])], interp, par)
                rows.append(d[d.candidate == c].assign(parent=par))
        if rows:
            par_t = pd.concat(rows, ignore_index=True)
            vs = vs.merge(par_t[["candidate", "parent", "delta_mean", "decision_vs_ref"]].rename(
                columns={"delta_mean": "delta_mean_vs_parent", "decision_vs_ref": "decision_vs_parent"}),
                on="candidate", how="left")
        if "lstm_price" in set(preds.candidate):
            lt = score(preds, interp, "lstm_price").pivot(index="candidate", columns="h", values="delta_ref") * 100
            vs = vs.merge(lt.add_prefix("vs_lstm_price_h").reset_index(), on="candidate", how="left")
        adopt = vs["decision_vs_ref"].eq("accept") & vs.get("decision_vs_parent", pd.Series("accept", index=vs.index)).fillna("accept").eq("accept")
        vs["adopted"] = adopt
    if args.period not in SELECTION:               # sub-periods, and Holm over the pre-registered family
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
    if args.period in SELECTION:                   # the selection rule applies to selection periods only
        vs.to_csv(tdir / f"{args.period}_vs_reference.csv", index=False)
    cols = (["period"] if "period" in s else []) + ["candidate", "h", "n", "RMSE", "RMSE_RW", "rel_impr", "seed_rel_min", "seed_rel_max", "R2_OS", "DirAcc",
            "years_better", "years", "CW_p", "CW_p_holm", "DM_p", "delta_ref", "years_better_ref", "DM_ref_p", "decision"] + (["CW_p_holm_family"] if "CW_p_holm_family" in s else [])
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(s[cols].round(4).to_string(index=False))
    print(f"\n{len(s)} candidate x horizon tests in the Holm family")
    if args.period in SELECTION:
        print(f"\nVersus the reference {ref} and each parent (pp; rule in EXPERIMENTS.md):")
        print(vs.round(3).to_string(index=False))


FREEZE_FILES = ["lab_config.yaml", "30_forecast_lab.py"] + [f"oilfc/lab/{m}.py" for m in ("data", "models", "protocol")]


def freeze_id() -> str:
    """Hash of the configuration and model code: forecasts from different code are never mixed in one test."""
    import hashlib

    h = hashlib.sha256()
    for n in FREEZE_FILES:
        h.update((CODE_DIR / n).read_bytes())
    return h.hexdigest()[:12]


def cmd_forecast(cfg, args):
    """Frozen forward test: forecasts from one origin (default: the latest row with data), each model refitted
    exactly as in evaluation (targets up to the end of Y-2, tuning on Y-1, Y = the origin's year). Append only."""
    store = load_store(cfg)
    origin = pd.Timestamp(args.as_of) if args.as_of else store.index.max()
    fid, log = freeze_id(), CODE_DIR / cfg["forward"]["log"]
    old = pd.read_csv(log, parse_dates=["origin"]) if log.exists() else pd.DataFrame()
    if len(old) and set(old["freeze_id"]) != {fid} and not args.new_freeze:
        raise SystemExit(f"log was written by freeze {sorted(set(old.freeze_id))}, code is {fid}: "
                         "pass --new-freeze only for a deliberately new forward test")
    if len(old) and (old["origin"] == origin).any():
        print(f"{origin.date()}: already logged"); return
    lcfg = dict(cfg, protocol=dict(cfg["protocol"], period_options={**cfg["protocol"].get("period_options", {}),
                                                                   "live": {"live_origin": str(origin.date())}}))
    rows = []
    for name in cfg["forward"]["models"]:
        p = run_candidate(lcfg, store, name, dict(cfg["candidates"][name]), [origin.year], period="live")
        p = p.groupby(["h", "origin", "base_price"], as_index=False)["pred"].mean()
        rows.append(p.assign(model=name))
    out = pd.concat(rows, ignore_index=True)
    out = pd.concat([out, out.drop_duplicates("h").assign(model="random_walk", pred=0.0)], ignore_index=True)
    out = out.assign(freeze_id=fid, created_utc=pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
                     forecast_price=out.base_price * np.exp(out.pred))
    log.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([old, out], ignore_index=True).to_csv(log, index=False)
    print(out[["origin", "model", "h", "base_price", "forecast_price"]].round(3).to_string(index=False))


def cmd_live_score(cfg, args):
    """Score logged forecasts whose target (h trading rows after the origin) is in the data."""
    store = load_store(cfg)
    log = CODE_DIR / cfg["forward"]["log"]
    f = pd.read_csv(log, parse_dates=["origin"])
    pos = store.index.get_indexer(f["origin"]) + f["h"].values
    ok = pos < len(store)
    f = f[ok].assign(target_date=store.index[pos[ok]], true_price=store["WTI"].values[pos[ok]])
    if f.empty:
        print("no matured forecasts yet"); return
    rw = f[f.model == "random_walk"].set_index(["origin", "h"])["forecast_price"]
    rows = []
    for (m, h), g in f.groupby(["model", "h"]):
        e = g.true_price - g.forecast_price
        erw = g.true_price - rw.loc[list(zip(g.origin, g.h))].values
        rows.append({"model": m, "h": h, "n": len(g), "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": e.abs().mean(),
                     "gain_vs_RW": 1 - np.sqrt(np.mean(e ** 2) / np.mean(erw ** 2)),
                     "DirAcc": float(np.mean(np.sign(g.true_price - g.base_price) == np.sign(g.forecast_price - g.base_price)))})
    t = pd.DataFrame(rows)
    t.to_csv(log.parent / "scores.csv", index=False)
    print(t.round(4).to_string(index=False))


def cmd_horizons(cfg, args):
    from oilfc.lab.horizons import evaluate, forecasts

    fc = forecasts(load_store(cfg), range(1990, 2024))
    per = {"1990-2023": (1990, 2023), "1990-2004": (1990, 2004), "2005-2014": (2005, 2014), "2015-2023": (2015, 2023)}
    ev = evaluate(fc, per)
    ev.to_csv(path(cfg, "results_dir", "tables", "horizons.csv"), index=False)
    t = ev[ev.period == "1990-2023"].pivot_table(index=["model", "sampling"], columns="h", values=["R2_OS", "CW_p"])
    print(t.round(3).to_string())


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
    sub.add_parser("horizons")
    fc = sub.add_parser("forecast")
    fc.add_argument("--as-of")
    fc.add_argument("--new-freeze", action="store_true")
    sub.add_parser("live-score")
    args = ap.parse_args()
    cfg = load_config(CODE_DIR / "lab_config.yaml")
    {"data": cmd_data, "run": cmd_run, "report": cmd_report, "horizons": cmd_horizons, "forecast": cmd_forecast,
     "live-score": cmd_live_score}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
