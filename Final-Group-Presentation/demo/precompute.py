"""Run both demos once from the command line: a check that they work, timing, and the fallback results the
slide shows if live inference is not possible on the presentation laptop.

    cd Final-Group-Presentation
    python demo/precompute.py                 # CPU (what the laptop will do)
    python demo/precompute.py --device cuda   # on the AWS GPU

Writes demo/inputs/ship_counter/precomputed/<sample>.json and prints, per sample, the ships found, the time,
and what the full pipeline (s05) found in the same window. Then runs the forecast time machine on the
preset dates and checks the live forecasts against Code/results/test_predictions_h*.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO.parent))

from demo import ship_counter as sc  # noqa: E402
from demo import time_machine as tm  # noqa: E402


def ships(device: str, min_score: float) -> bool:
    t0 = time.time()
    model, info = sc.load_detector(device=device)
    print(f"detector: {info['file']} epoch {info['epoch']}, {info['n_params']:,} weights, loaded in "
          f"{time.time() - t0:.1f}s on {device}")
    ok = True
    for s in sc.load_samples():
        rgb, nir = sc.read_sample(s)
        found, sec = sc.detect(model, rgb, nir, device=device)
        sc.save_precomputed(s["id"], found, sec, device)
        k = sc.keep(found, min_score)
        sm = sc.summarize(k)
        line = (f"  {s['id']:18s} {rgb.shape[1]}x{rgb.shape[0]} ({sc.n_tiles(*rgb.shape[:2])} tiles) {sec:5.1f}s  "
                f"ships {sm['n_ships']:3d}  tanker-size {sm['n_large']:3d}  {sm['mbbl_large']:.1f} Mbbl")
        if "pipeline_ships" in s:
            line += f"   | s05: ships {s['pipeline_ships']}, tanker-size {s['pipeline_large']}"
        gt = sc.read_labels(s, rgb.shape[1], rgb.shape[0])
        if gt is not None:
            r = sc.score_against_labels(k, gt)
            line += f"   | labels {r['n_labels']}: hits {r['hits']} false alarms {r['false_alarms']} misses {r['misses']}"
        print(line)
        if "pipeline_large" in s and abs(sm["n_large"] - s["pipeline_large"]) > max(3, 0.3 * s["pipeline_large"]):
            print("    WARNING: tanker count far from the s05 run on the same window")
            ok = False
    return ok


def forecasts() -> bool:
    t0 = time.time()
    fc = tm.load_forecaster()
    print(f"forecaster: {len(fc.test_dates)} test origins, loaded in {time.time() - t0:.1f}s")
    ok = True
    for label, d in tm.preset_dates(fc).items():
        r = tm.forecast(fc, d)
        cells = "  ".join(f"h={h}: {p:6.2f} (actual {a:6.2f})" for h, p, a in
                          zip(r["horizons"], r["forecast"], r["actual"]))
        print(f"  {label:32s} {r['origin'].date()} WTI {r['price']:.2f}   {cells}")
    for h in fc.data.horizons:                      # same numbers as main_model.test?
        f = tm.RESULTS / f"test_predictions_h{h}.csv"
        if not f.exists():
            continue
        saved = pd.read_csv(f, parse_dates=["origin_date"]).set_index("origin_date")["pred_price"]
        live = pd.Series({d: tm.forecast(fc, d)["forecast"][fc.data.horizons.index(h)] for d in saved.index[:40]})
        err = float(np.abs(live - saved.loc[live.index]).max())
        print(f"  h={h}: max |live - saved test forecast| over 40 origins = {err:.4f} USD")
        ok &= err < 0.05
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--skip-ships", action="store_true")
    ap.add_argument("--skip-forecast", action="store_true")
    args = ap.parse_args()
    ok = True
    if not args.skip_ships:
        ok &= ships(args.device, args.min_score)
    if not args.skip_forecast:
        ok &= forecasts()
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED (see above)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
