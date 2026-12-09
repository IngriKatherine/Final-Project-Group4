"""
23_cra_cnn_feature.py  -  Chronos-feature LSTM + image-CNN input (issue #10 pipeline; owner: image CNN)

Same refits, seeds, samples, loss mask, point-in-time GPR and model as
20_cra_followup_train.py; the only change is one more input column:

    cnn_up = walk-forward image-CNN P(up) for the same horizon (22_image_cnn_feature.py),
             last chart dated on or before day t

so differences from the Chronos-feature LSTM ("cfl") come from the CNN input alone.
Each run also predicts with cnn_up set to its training mean (0 after scaling) to measure
how much the trained network relies on it; the variable-selection weight of cnn_up is
reported too. Like the follow-up, this was designed after 2026 results were seen, so
2026 is labelled "seen before; not a holdout".

Outputs (stem = cflcnn_h{h}_y{year}_s{seed}), under {follow-up results_dir}_cnn/
  predictions/{stem}.csv    incl. pred_price_nocnn
  runs/{stem}.json          metrics, history, variable-selection weights
  models/{stem}.pt
  tables/metrics.csv, tests.csv, vsn_weights.csv, summary.md

Usage
  python 22_image_cnn_feature.py --refresh     # once: the feature file
  python 23_cra_cnn_feature.py
  python 23_cra_cnn_feature.py --horizons 5 --force
  python 23_cra_cnn_feature.py --eval-only
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oilfc.cnn_feature import cnn_on_calendar, feature_file, load_cnn_prob
from oilfc.cra_data import FEATURES, build_refit, load_prior
from oilfc.cra_followup_model import build_followup_model
from oilfc.cra_gpr import load_followup_data
from oilfc.cra_metrics import holm, pesaran_timmermann
from oilfc.cra_model import predict_cra, train_cra
from oilfc.metrics import all_metrics, clark_west, diebold_mariano, oos_r2
from oilfc.models import count_parameters
from oilfc.utils import CODE_DIR, get_device, import_script, load_config, load_json, path, save_json, set_seed

frame = import_script("17_cra_train.py").frame
ev18 = import_script("18_cra_evaluate.py")
CNN = "cnn_up"
MODEL = "cflcnn"
LABELS = {**ev18.LABELS, "cfl": "Chronos-feature LSTM", MODEL: "Chronos-feature LSTM + CNN",
          MODEL + "0": "Chronos-feature LSTM + CNN, CNN masked"}


def configs():
    cfg = load_config(CODE_DIR / "cra_config.yaml")
    fu = load_config(CODE_DIR / "cra_followup.yaml")
    base = load_config()
    fcfg = {**cfg, "paths": {**cfg["paths"], **fu["paths"]}}                       # where the cfl runs live
    out = Path(fcfg["paths"]["results_dir"]).as_posix().rstrip("/") + "_cnn"
    run_cfg = {**fcfg, "paths": {**fcfg["paths"], "results_dir": out}, "model": fu["model"], "training": fu["training"]}
    return cfg, fu, base, fcfg, run_cfg


def config_hash(cfg: dict, fu: dict, base: dict) -> str:
    keys = {k: cfg[k] for k in ("framing", "evaluation", "data", "chronos")}
    keys.update({k: fu[k] for k in ("model", "training", "gpr")})
    keys["cnn_feature"] = hashlib.sha1(feature_file(base).read_bytes()).hexdigest()   # retrain if the feature changes
    return hashlib.sha1(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:12]


def masked(split):
    X = split.X.copy()
    X[:, :, -1] = 0.0                                  # cnn_up is the last column; 0 = its training mean
    return dataclasses.replace(split, X=X)


# -----------------------------------------------------------------------------
def train(cfg, fu, base, fcfg, run_cfg, horizons, force):
    ev = cfg["evaluation"]
    device = get_device()
    lv, feats = load_followup_data(cfg, fu)
    prior = load_prior(cfg)
    prob = load_cnn_prob(base)
    chash = config_hash(cfg, fu, base)
    features = FEATURES + [CNN]
    for sub in ("predictions", "runs", "models"):
        path(run_cfg, "results_dir", sub).mkdir(parents=True, exist_ok=True)

    for h in horizons:
        f_h = feats.assign(**{CNN: cnn_on_calendar(base, h, lv.index, prob).values})
        first_cnn = f_h[CNN].first_valid_index()
        gaps = f_h.index[(f_h.index >= first_cnn) & f_h[CNN].isna()]
        if len(gaps):   # build_refit would silently fill these with 0
            raise ValueError(f"cnn_up missing on {len(gaps)} day(s) from {gaps[0].date()} to {gaps[-1].date()}; "
                             "rerun 22_image_cnn_feature.py --refresh so the OHLCV file reaches the end of levels.csv")
        print(f"h={h}: cnn_up available from {first_cnn.date()}; inputs {features}")
        for year in ev["test_years"] + ev["holdout_years"]:
            refit = build_refit(cfg, lv, f_h, prior, h, year, features=features)
            tr, va, te = (refit.splits[k] for k in ("train", "val", "eval"))
            n = {k: len(s.z) for k, s in refit.splits.items()}
            ref = path(fcfg, "results_dir", "runs", f"cfl_h{h}_y{year}_s{ev['seeds'][0]}.json")
            same = "" if not ref.exists() else (" (same samples as cfl)" if load_json(ref)["n"] == n
                                                 else f" WARNING: cfl had {load_json(ref)['n']}")
            print(f"h={h} year={year}: train {n['train']} val {n['val']} eval {n['eval']}{same}")
            for seed in ev["seeds"]:
                stem = f"{MODEL}_h{h}_y{year}_s{seed}"
                summary_file = path(run_cfg, "results_dir", "runs", f"{stem}.json")
                if summary_file.exists() and not force:
                    old = load_json(summary_file)
                    if old.get("config_hash") == chash and old.get("status") == "complete":
                        continue
                set_seed(seed)
                model = build_followup_model(fu, n_features=len(features))
                model, hist = train_cra(model, tr, va, run_cfg, device, seed)
                q_ev, g_ev, w_ev = predict_cra(model, te, device)
                q_va, _, _ = predict_cra(model, va, device)
                q_ev0, _, _ = predict_cra(model, masked(te), device)
                q_va0, _, _ = predict_cra(model, masked(va), device)
                df_ev = frame(te, q_ev[:, 1], q_ev, g_ev)
                df_ev["pred_price_nocnn"] = te.base_price * np.exp(q_ev0[:, 1])
                df_va, df_va0 = frame(va, q_va[:, 1]), frame(va, q_va0[:, 1])
                df_ev.to_csv(path(run_cfg, "results_dir", "predictions", f"{stem}.csv"), index=False)
                torch.save(model.state_dict(), path(run_cfg, "results_dir", "models", f"{stem}.pt"))
                w = dict(zip(refit.features, map(float, w_ev)))
                summary = {"run": stem, "model": MODEL, "horizon": h, "year": year, "seed": seed,
                           "config_hash": chash, "status": "complete", "n": n, "features": refit.features,
                           "n_params": count_parameters(model), "history": hist,
                           "val": all_metrics(df_va.true_price, df_va.pred_price, df_va.base_price),
                           "val_nocnn": all_metrics(df_va0.true_price, df_va0.pred_price, df_va0.base_price),
                           "eval": all_metrics(df_ev.true_price, df_ev.pred_price, df_ev.base_price),
                           "gate_eval_mean": float(g_ev.mean()), "vsn_weights": w}
                save_json(summary, summary_file)
                rank = sorted(w, key=w.get, reverse=True).index(CNN) + 1
                print(f"   {stem}: epochs {hist['epochs_run']:3d}  val RMSE {summary['val']['RMSE']:.3f} "
                      f"(CNN masked {summary['val_nocnn']['RMSE']:.3f})  eval RMSE {summary['eval']['RMSE']:.3f}  "
                      f"cnn_up weight {w[CNN]:.3f} (rank {rank}/{len(w)})", flush=True)


# -----------------------------------------------------------------------------
def evaluate(cfg, fu, base, fcfg, run_cfg, horizons):
    ev = cfg["evaluation"]
    years = ev["test_years"] + ev["holdout_years"]
    periods = {f"test {ev['test_years'][0]}-{ev['test_years'][-1]}": ev["test_years"],
               "2026 (seen before; not a holdout)" if ev["holdout_years"] == [2026] else
               "holdout " + "-".join(map(str, ev["holdout_years"])) + " (seen before)": ev["holdout_years"]}
    metric_rows, test_rows, w_rows = [], [], []

    for h in horizons:
        seeds = {MODEL: ev18.load_runs(run_cfg, MODEL, h, years), "cfl": ev18.load_runs(fcfg, "cfl", h, years)}
        try:
            seeds["lstm"] = ev18.load_runs(cfg, "lstm", h, years)
        except FileNotFoundError:
            print(f"h={h}: original LSTM runs (17_cra_train.py) not found, left out")
        cols = ["origin_date", "target_date", "base_price", "true_price", "pred_price"]
        seeds[MODEL + "0"] = [fr.assign(pred_price=fr.pred_price_nocnn)[cols] for fr in seeds[MODEL]]
        f = {m: ev18.seed_mean(fr) for m, fr in seeds.items()}
        common = set.intersection(*(set(d.origin_date) for d in f.values()))
        if any(len(d) != len(common) for d in f.values()):
            print(f"h={h}: models cover different origins; using the {len(common)} they share")
        f = {m: d[d.origin_date.isin(common)].sort_values("origin_date").reset_index(drop=True) for m, d in f.items()}
        b0 = f[MODEL][["origin_date", "target_date", "base_price", "true_price"]]
        f["rw"] = b0.assign(pred_price=b0.base_price)

        for pname, pyears in periods.items():
            sel = b0.target_date.dt.year.isin(pyears).values
            g = {m: d.loc[sel].reset_index(drop=True) for m, d in f.items()}
            y, b = g["rw"].true_price.values, g["rw"].base_price.values
            act = np.log(y / b)
            for m, d in g.items():
                pr = np.log(d.pred_price.values / b)
                metric_rows.append({"period": pname, "horizon": h, "model": LABELS[m], "n": int(sel.sum()),
                                    **all_metrics(y, d.pred_price, b), "R2_oos_vs_RW": oos_r2(y, d.pred_price, b),
                                    "corr_pred_actual": np.corrcoef(pr, act)[0, 1] if pr.std() > 0 else np.nan})

            def add(model, vs, nested):
                r = {"period": pname, "horizon": h, "model": LABELS[model], "vs": LABELS[vs],
                     **diebold_mariano(y, g[model].pred_price, g[vs].pred_price, h=h)}
                if nested:
                    r.update(clark_west(y, g[vs].pred_price, g[model].pred_price, h=h))
                test_rows.append(r)

            add(MODEL, "cfl", True)         # primary: does the CNN input help? (cfl = the same model without it)
            add(MODEL, MODEL + "0", False)  # reliance of the trained network on the input
            add(MODEL, "rw", True)
            step = np.arange(0, len(y), h)  # non-overlapping origins
            for m in (MODEL, "cfl"):
                pt = pesaran_timmermann(act[step], np.log(g[m].pred_price.values / b)[step])
                test_rows.append({"period": pname, "horizon": h, "model": LABELS[m], "vs": "direction (PT)",
                                  "PT": pt["PT"], "PT_p_value": pt["PT_p_value"], "hit_rate": pt["hit_rate"],
                                  "n_nonoverlap": pt["n"]})

        for s in ev["seeds"]:
            for yr in ev["test_years"]:
                w = load_json(path(run_cfg, "results_dir", "runs", f"{MODEL}_h{h}_y{yr}_s{s}.json"))["vsn_weights"]
                w_rows.append({"horizon": h, **w})

    metrics, tests = pd.DataFrame(metric_rows), pd.DataFrame(test_rows)
    primary = (tests.model == LABELS[MODEL]) & (tests.vs == LABELS["cfl"])
    tests["p_holm_primary"] = np.nan
    for pname in periods:
        k = primary & (tests.period == pname)
        tests.loc[k, "p_holm_primary"] = holm(tests.loc[k, "p_value"].values)
    wt = pd.DataFrame(w_rows).groupby("horizon").mean().T
    ranks = wt.rank(ascending=False).astype(int)

    tab = path(run_cfg, "results_dir", "tables")
    tab.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(tab / "metrics.csv", index=False)
    tests.to_csv(tab / "tests.csv", index=False)
    wt.to_csv(tab / "vsn_weights.csv")
    cols = ["period", "horizon", "model", "RMSE", "MAE", "DirAcc", "R2_oos_vs_RW", "corr_pred_actual"]
    dm_cols = ["period", "horizon", "model", "vs", "DM", "p_value", "p_holm_primary", "CW", "CW_p_value"]
    pt_cols = ["period", "horizon", "model", "hit_rate", "PT", "PT_p_value", "n_nonoverlap"]
    cnn_line = ", ".join(f"h={h}: {wt.loc[CNN, h]:.3f} (rank {ranks.loc[CNN, h]} of {len(wt)}; uniform = {1 / len(wt):.3f})"
                         for h in wt.columns)
    with open(tab / "summary.md", "w") as fh:
        fh.write("Designed after the first results were seen; the last period is not an untouched holdout.\n\n")
        fh.write(metrics[cols].round(4).to_markdown(index=False) + "\n\n")
        fh.write(tests[tests.DM.notna()][dm_cols].round(4).to_markdown(index=False) + "\n\n")
        fh.write(tests[tests.vs == "direction (PT)"][pt_cols].round(4).to_markdown(index=False) + "\n\n")
        fh.write(f"Variable-selection weight of cnn_up (test years, mean over seeds): {cnn_line}\n")
    pd.set_option("display.width", 250)
    print(metrics[cols].round(4).to_string(index=False))
    print(tests[tests.DM.notna()][dm_cols].round(4).to_string(index=False))
    print(f"\ncnn_up variable-selection weight: {cnn_line}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", nargs="+", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="retrain even if a matching run exists")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    cfg, fu, base, fcfg, run_cfg = configs()
    horizons = args.horizons or cfg["framing"]["horizons"]
    if not args.eval_only:
        train(cfg, fu, base, fcfg, run_cfg, horizons, args.force)
    evaluate(cfg, fu, base, fcfg, run_cfg, horizons)


if __name__ == "__main__":
    main()
