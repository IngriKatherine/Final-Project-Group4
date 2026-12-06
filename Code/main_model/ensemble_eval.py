"""
Forecast combinations of the LSTM reference and the TDNN, from the forecasts saved by
main_model/experiments.py. No training.

Combinations (fixed in advance, equal weights, nothing tuned):
  LSTM                      reference variant, mean of its seeds
  TDNN                      tdnn variant, mean of its seeds
  LSTM + TDNN               average of the two forecasts (log returns)
  LSTM + TDNN, half to RW   the same forecast shrunk halfway towards the random walk (return x 0.5)

Each combination is tested against the LSTM reference (Diebold-Mariano, Holm over combinations and
horizons) and against the random walk (Diebold-Mariano and Clark-West), on validation and test.
NOTE: designed after the experiments.py test results were seen, so this is an exploratory check,
not an untouched test.

Outputs (Code/results/experiments/)
  ensemble_metrics.csv, ensemble_tests.csv, ensemble_summary.md

Usage (from Code/):
    python -m main_model.ensemble_eval
    python -m main_model.ensemble_eval --seeds 0 1 2
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from main_model.data import prepare
from main_model.experiments import out, variant_cfg
from main_model.significance import clark_west, diebold_mariano, holm
from project import load_config


def seed_mean(cfg: dict, variant: str, split: str, seeds: list[int]) -> np.ndarray:
    return np.mean([np.load(out(cfg, "predictions", f"{variant}_s{s}.npz"))[split] for s in seeds], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    cfg = load_config()
    data = prepare(variant_cfg(cfg, "reference"))      # same origins, prices and target scaling as every variant

    rows, tests = [], []
    for split in ("val", "test"):
        idx = data.splits[split]
        r_lstm = data.returns(seed_mean(cfg, "reference", split, args.seeds))
        r_tdnn = data.returns(seed_mean(cfg, "tdnn", split, args.seeds))
        combos = {"LSTM": r_lstm, "TDNN": r_tdnn, "LSTM + TDNN": (r_lstm + r_tdnn) / 2,
                  "LSTM + TDNN, half to RW": 0.5 * (r_lstm + r_tdnn) / 2, "Random walk": np.zeros_like(r_lstm)}
        price = {k: data.price[idx, None] * np.exp(r) for k, r in combos.items()}
        for j, h in enumerate(data.horizons):
            ok = ~np.isnan(data.y[idx, j])
            y, b = data.true_price[idx, j][ok], data.price[idx][ok]
            f = {k: p[ok, j] for k, p in price.items()}
            mse_rw = np.mean((y - b) ** 2)
            move = np.sign(y - b)
            nz = move != 0                                          # zero moves are forward-filled holidays
            for k, p in f.items():
                rows.append({"split": split, "horizon": h, "model": k, "n": int(ok.sum()),
                             "rmse_usd": float(np.sqrt(np.mean((y - p) ** 2))), "mae_usd": float(np.mean(np.abs(y - p))),
                             "dir_acc": np.nan if k == "Random walk" else float(np.mean(np.sign(p - b)[nz] == move[nz])),
                             "R2_oos_vs_RW": float(1 - np.mean((y - p) ** 2) / mse_rw)})
            for k in ("TDNN", "LSTM + TDNN", "LSTM + TDNN, half to RW"):
                tests.append({"split": split, "horizon": h, "test": f"{k} vs LSTM", "primary": True,
                              **diebold_mariano(y, f[k], f["LSTM"], h)})
            for k in ("LSTM", "TDNN", "LSTM + TDNN", "LSTM + TDNN, half to RW"):
                tests.append({"split": split, "horizon": h, "test": f"{k} vs random walk", "primary": False,
                              **diebold_mariano(y, f[k], b, h), **clark_west(y, b, f[k], h)})

    metrics, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    tests["p_holm"] = np.nan
    for split in ("val", "test"):
        k = tests.primary & (tests.split == split)
        tests.loc[k, "p_holm"] = holm(tests.loc[k, "p_value"].values)
    metrics.to_csv(out(cfg, "ensemble_metrics.csv"), index=False)
    tests.to_csv(out(cfg, "ensemble_tests.csv"), index=False)
    dcols = ["split", "horizon", "test", "DM", "p_value", "p_holm", "CW", "CW_p_value"]
    with open(out(cfg, "ensemble_summary.md"), "w") as fh:
        fh.write(f"Equal-weight combinations fixed in advance; seeds {args.seeds}. Designed after the experiments.py "
                 "test results were seen: an exploratory check, not an untouched test.\n\n")
        fh.write(metrics.round(4).to_markdown(index=False) + "\n\n" + tests[dcols].round(4).to_markdown(index=False) + "\n")
    pd.set_option("display.width", 250)
    print(metrics.round(4).to_string(index=False))
    print(tests[dcols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
