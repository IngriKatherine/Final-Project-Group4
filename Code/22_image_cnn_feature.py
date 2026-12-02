"""
22_image_cnn_feature.py  -  Walk-forward image-CNN P(up) for every day: an LSTM input (owner: image CNN)

For each horizon, seed and calendar year Y (from cnn_feature.first_year on), train the
CNN of 09_image_cnn.py only on charts whose target date is before 1 January Y, then
predict every chart dated in Y. Every value is therefore out of sample, also on the days
the LSTMs train on (see oilfc/cnn_feature.py for why that matters).

Settings: image_cnn (chart style, CNN training) and cnn_feature in config.yaml.

Outputs
  results/cnn_feature/cnn_prob.csv           date, horizon, prob_up (mean over seeds), n_seeds, model_year
  results/cnn_feature/cnn_prob_quality.csv   out-of-sample accuracy / AUC of the feature itself, per year
  results/cnn_feature/cache/h{h}_y{Y}_s{seed}.csv   one file per CNN fit, so the script can resume

Usage
  python 22_image_cnn_feature.py --refresh       # first re-download CL=F OHLCV up to today (needed for 2026)
  python 22_image_cnn_feature.py
  python 22_image_cnn_feature.py --horizons 1 --seeds 0
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from oilfc.cnn_feature import chart_samples, feature_file, settings, year_split
from oilfc.direction import direction_metrics
from oilfc.imaging import clean_ohlcv
from oilfc.utils import CODE_DIR, get_device, import_script, load_config, path

cnn09 = import_script("09_image_cnn.py")


def default_horizons(cfg: dict) -> list[int]:
    hs = set(cfg["framing"]["horizons"])
    f = CODE_DIR / "cra_config.yaml"
    if f.exists():
        hs |= set(load_config(f)["framing"]["horizons"])
    return sorted(hs)


def refresh_ohlcv(cfg: dict, source: str) -> None:
    fetch = import_script("01_fetch_data.py")
    tk = cfg["data"]["ohlcv_tickers"][source]
    end = (dt.date.today() + dt.timedelta(days=1)).isoformat()      # yfinance's end is exclusive
    o = fetch.fetch_ohlcv(tk, cfg["data"]["start_date"], end)
    o.to_csv(path(cfg, "raw_dir", f"ohlcv_{source}.csv"))
    print(f"Refreshed {tk}: {len(o)} rows, {o.index[0].date()} to {o.index[-1].date()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", nargs="+", type=int, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--refresh", action="store_true", help="re-download the OHLCV file up to today first")
    ap.add_argument("--force", action="store_true", help="refit even if a cached fit exists")
    args = ap.parse_args()

    cfg = load_config()
    fs = settings(cfg)
    s = {**cnn09.DEFAULTS, **cfg.get("image_cnn", {})}
    horizons = args.horizons or fs["horizons"] or default_horizons(cfg)
    seeds = args.seeds or fs["seeds"] or cfg["experiments"]["seeds"]
    if args.refresh:
        refresh_ohlcv(cfg, s["source"])

    imgs, img_dates = cnn09.load_images(cfg, s)
    ohlcv = clean_ohlcv(pd.read_csv(path(cfg, "raw_dir", f"ohlcv_{s['source']}.csv"), index_col=0,
                                    parse_dates=True), verbose=False)
    device = get_device()
    years = list(range(fs["first_year"], img_dates[-1].year + 1))
    cache = path(cfg, "results_dir", "cnn_feature", "cache")
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Walk-forward CNN ({s['style']}): horizons {horizons}, seeds {seeds}, years {years[0]}-{years[-1]}, "
          f"device {device}")

    labels = {}
    for h in horizons:
        smp = chart_samples(ohlcv, s["window"], h)
        assert len(smp) == len(imgs), "charts and samples out of step"
        labels[h] = smp
        for seed in seeds:
            for year in years:
                f = cache / f"h{h}_y{year}_s{seed}.csv"
                if f.exists() and not args.force:
                    continue
                tr, va = year_split(smp, year, h, s["val_frac"])
                pred = smp[smp.date.dt.year == year]
                if len(tr) < fs["min_train"] or len(va) == 0 or pred.empty:
                    print(f"   h={h} s{seed} {year}: skipped (train {len(tr)}, val {len(va)}, to predict {len(pred)})")
                    continue
                model, hist = cnn09.train_cnn(imgs[tr.img_idx.values], tr.true_up.values, imgs[va.img_idx.values],
                                              va.true_up.values, s, seed, device, verbose=False)
                prob = cnn09.predict_proba(model, imgs[pred.img_idx.values], device)
                pd.DataFrame({"date": pred.date.values, "horizon": h, "seed": seed, "model_year": year,
                              "prob_up": prob, "n_train": len(tr), "best_epoch": hist["best_epoch"]}).to_csv(f, index=False)
                print(f"   h={h} s{seed} {year}: train {len(tr):>5}  val {len(va):>4}  best epoch {hist['best_epoch']:>2}"
                      f"  -> {len(pred)} days, mean P(up) {prob.mean():.3f}", flush=True)

    # combine seeds
    parts = [pd.read_csv(cache / f"h{h}_y{y}_s{sd}.csv", parse_dates=["date"])
             for h in horizons for sd in seeds for y in years if (cache / f"h{h}_y{y}_s{sd}.csv").exists()]
    allp = pd.concat(parts, ignore_index=True)
    out = (allp.groupby(["date", "horizon"])
           .agg(prob_up=("prob_up", "mean"), n_seeds=("seed", "nunique"), model_year=("model_year", "first"))
           .reset_index().sort_values(["horizon", "date"]))
    if (out.n_seeds != len(seeds)).any():
        print(f"WARNING: {int((out.n_seeds != len(seeds)).sum())} rows averaged over fewer than {len(seeds)} seeds")
    out.to_csv(feature_file(cfg), index=False)

    # how good is the feature on its own (out of sample, every year)?
    q = []
    for h in horizons:
        j = out[out.horizon == h].merge(labels[h][["date", "true_up", "tie"]], on="date")
        j = j[j.true_up.notna() & ~j.tie]
        for yr, g in j.groupby(j.date.dt.year):
            m = direction_metrics(g.true_up.astype(int), (g.prob_up >= 0.5).astype(int), g.prob_up)
            q.append({"horizon": h, "year": yr, **{k: m[k] for k in ("n", "Acc", "share_up_true", "share_up_pred", "AUC")}})
        m = direction_metrics(j.true_up.astype(int), (j.prob_up >= 0.5).astype(int), j.prob_up)
        q.append({"horizon": h, "year": "all", **{k: m[k] for k in ("n", "Acc", "share_up_true", "share_up_pred", "AUC")}})
    q = pd.DataFrame(q)
    q.to_csv(path(cfg, "results_dir", "cnn_feature", "cnn_prob_quality.csv"), index=False)
    print(f"\nSaved {len(out)} rows to {feature_file(cfg)}")
    print(q[q.year == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
