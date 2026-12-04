"""
11_regime_rnn.py  -  Regime shifting inside the LSTM / GRU

Adds the Markov-switching volatility regime of 10_regimes.py to the recurrent networks
in two ways, and asks whether either beats the same network without it.

  1. Regime as an INPUT (models lstm, gru; feature sets *_regime)
       the usual inputs + P_STRESS, the filtered probability of the stressed regime
  2. Regime-SWITCHING network (models rslstm, rsgru; oilfc.models.RegimeSwitchingRNN)
       one shared LSTM/GRU, one output head per regime, blended by P_STRESS:
       y_hat = (1 - p) * head_calm(h_T) + p * head_stress(h_T)
       the neural counterpart of a Markov-switching regression

P_STRESS is causal: the regime model is estimated on training data only, and its filter
uses returns up to each day, so it is known at every forecast origin.

Every run is an ordinary 04_train_rnn.py run (same windows, splits, scalers, training loop,
seeds), so results sit next to the existing lstm/gru runs and resume the same way.

Comparison (seed-averaged forecasts on the common test origins)
  * RMSE and RMSE / random walk, with a Diebold-Mariano test against the random walk
  * DM test against the CONTROL: the same cell with the same inputs minus the regime
    (lstm/price_regime and rslstm/price_regime are both compared with lstm/price_only)
  * RMSE in calm and stressed test days (regime at the origin)
  * mean +- std of the per-seed test RMSE

Outputs
  results/tables/regime_rnn_comparison.csv / .md
  (and every run's usual files: results/predictions, results/models, results/tables/runs)

Usage
  python 10_regimes.py                 # first: writes results/regimes/regime_probs.csv
  python 11_regime_rnn.py              # all models x regime sets x horizons x seeds
  python 11_regime_rnn.py --models rslstm --features price_regime --horizons 5
  python 11_regime_rnn.py --table-only # rebuild the table from finished runs
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from oilfc.data import REGIME_SETS
from oilfc.metrics import diebold_mariano, rmse
from oilfc.models import REGIME_SWITCHING
from oilfc.utils import import_script, load_config, load_json, path, run_name

MODELS = ["lstm", "gru", "rslstm", "rsgru"]
LABEL = {"lstm": "LSTM", "gru": "GRU", "rslstm": "RS-LSTM", "rsgru": "RS-GRU"}


def control_of(model: str, features: str) -> tuple[str, str]:
    """The same cell with the same inputs, without any regime information."""
    return LABEL[REGIME_SWITCHING.get(model, model)], REGIME_SETS[features]


def seed_rmse(cfg, model, features, h, seeds) -> tuple[float, float]:
    vals = []
    for s in seeds:
        f = path(cfg, "results_dir", "tables", "runs", f"{run_name(model, features, h, s)}.json")
        if f.exists():
            vals.append(load_json(f)["test"]["RMSE"])
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (np.nan, np.nan)


def comparison(cfg, models, feature_sets, horizons, seeds) -> pd.DataFrame:
    reg = import_script("10_regimes.py")
    fc = reg.load_forecasts(path(cfg, "results_dir", "predictions"))
    probs = pd.read_csv(path(cfg, "results_dir", "regimes", "regime_probs.csv"), index_col=0, parse_dates=True)
    regime_at = probs["regime_filtered"]
    rows = []
    for h in horizons:
        rw = fc.get(("Random walk", "price_only", h))
        for model in models:
            for fs in feature_sets:
                key, ctrl_key = (LABEL[model], fs, h), (*control_of(model, fs), h)
                if key not in fc or rw is None:
                    continue
                d, c = fc[key], fc.get(ctrl_key)
                idx = d.index.intersection(rw.index)
                if c is not None:
                    idx = idx.intersection(c.index)
                y, yh, yb = (d.loc[idx, "true_price"].to_numpy(), d.loc[idx, "pred_price"].to_numpy(),
                             rw.loc[idx, "pred_price"].to_numpy())
                mean_s, std_s = seed_rmse(cfg, model, fs, h, seeds)
                row = {"horizon": h, "model": LABEL[model], "features": fs,
                       "control": f"{ctrl_key[0]} / {ctrl_key[1]}", "n_seeds": int(d["n_seeds"].iloc[0]),
                       "n": len(idx), "RMSE": rmse(y, yh), "RMSE_seed_mean": mean_s, "RMSE_seed_std": std_s,
                       "RMSE_vs_RW": rmse(y, yh) / rmse(y, yb),
                       "DM_p_vs_RW": diebold_mariano(y, yh, yb, h=h)["p_value"]}
                if c is not None:
                    yc = c.loc[idx, "pred_price"].to_numpy()
                    dm = diebold_mariano(y, yh, yc, h=h)
                    row.update(RMSE_control=rmse(y, yc), RMSE_vs_control=rmse(y, yh) / rmse(y, yc),
                               DM_vs_control=dm["DM"], DM_p_vs_control=dm["p_value"])
                r_at = regime_at.reindex(idx).to_numpy()
                for name in ("calm", "stressed"):
                    m = r_at == name
                    row[f"RMSE_{name}"] = rmse(y[m], yh[m]) if m.sum() else np.nan
                    if c is not None and m.sum():
                        row[f"RMSE_{name}_vs_control"] = rmse(y[m], yh[m]) / rmse(y[m], yc[m])
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--features", nargs="+", default=list(REGIME_SETS), choices=list(REGIME_SETS))
    ap.add_argument("--horizons", nargs="+", type=int, default=cfg["framing"]["horizons"])
    ap.add_argument("--seeds", nargs="+", type=int, default=cfg["experiments"]["seeds"])
    ap.add_argument("--force", action="store_true", help="retrain runs that already exist")
    ap.add_argument("--table-only", action="store_true", help="only rebuild the comparison table")
    args = ap.parse_args()

    if not args.table_only:
        run_single = import_script("04_train_rnn.py").run_single
        grid = [(m, f, h, s) for h in args.horizons for f in args.features for m in args.models for s in args.seeds]
        for k, (m, f, h, s) in enumerate(grid, 1):
            print(f"[{k}/{len(grid)}] {run_name(m, f, h, s)}", flush=True)
            run_single(cfg, m, f, h, s, force=args.force, verbose=False)

    tab = comparison(cfg, args.models, args.features, args.horizons, args.seeds)
    if tab.empty:
        print("no finished runs to compare")
        return
    tdir = path(cfg, "results_dir", "tables")
    tab.to_csv(tdir / "regime_rnn_comparison.csv", index=False)
    cols = ["horizon", "model", "features", "control", "RMSE", "RMSE_seed_std", "RMSE_vs_RW", "DM_p_vs_RW",
            "RMSE_vs_control", "DM_p_vs_control", "RMSE_calm_vs_control", "RMSE_stressed_vs_control"]
    (tdir / "regime_rnn_comparison.md").write_text(
        "Seed-averaged test forecasts. RMSE_vs_* < 1 means better than the random walk / the control "
        "(same network, same inputs, no regime). *_calm / *_stressed: test days by the filtered regime "
        "at the forecast origin.\n\n" + tab[[c for c in cols if c in tab]].round(4).to_markdown(index=False) + "\n")
    print(tab[[c for c in cols if c in tab]].round(3).to_string(index=False))
    print(f"\n-> {tdir / 'regime_rnn_comparison.md'}")


if __name__ == "__main__":
    main()
