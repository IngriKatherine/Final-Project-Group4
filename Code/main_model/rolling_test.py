"""
Rolling (walk-forward) test of the LSTM + TDNN forecast combination.

Why: the equal-weight average of the LSTM and TDNN had the lowest RMSE on the 2026 test year, but the
idea came after the 2026 results were seen and the gains were not significant. This re-tests it on
years that played no part in choosing it.

Plan, fixed before running (do not change after seeing results)
  Test years   2019 to 2024 (default): for year Y the models train on targets up to Y-2, choose the
               best epoch on Y-1 and forecast every origin in Y. Only the past is ever used.
  Models       LSTM = experiments.py "reference" (chart off); TDNN = "tdnn"; same training loop.
  Combination  50/50 average of the two seed-averaged forecasts (log returns). Nothing is tuned.
  Index        RMSE in USD per barrel.
  Verified if, at a horizon, all three hold (Holm correction over the three horizons, p < 0.05):
               (a) the combination has lower RMSE than the LSTM in a majority of the test years,
               (b) it beats the LSTM on all test days pooled (Diebold-Mariano), and
               (c) it beats the random walk on all test days pooled (Clark-West).
               (c) matters: averaging two forecasts that only add noise also lowers their error, so
               (a) and (b) can hold even when neither model has any skill. Only (c) shows real skill.
  Satellite    The Hormuz supply inputs start in 2023, so most training windows contain none; they are
               switched off (set to their training mean) in every year for both models. This tests the
               architecture combination, not the satellite inputs.
  2025 and 2026 were already seen (validation and test of the main setup); if you add them with
  --years they are reported but marked as seen.

Outputs (Code/results/rolling/)
  runs/{variant}_y{year}_s{seed}.json, predictions/{variant}_y{year}_s{seed}.npz
  by_year.csv, pooled.csv, summary.md

Usage (from Code/):
    python -u -m main_model.rolling_test                  # years 2019-2024, seeds 0 1
    python -u -m main_model.rolling_test --eval-only
"""
from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader

from main_model.chart_ablation import fit
from main_model.data import AVAILABLE_FLAG, SUPPLY_COLUMNS, WindowDataset, prepare
from main_model.experiments import variant_cfg
from main_model.model import get_device, predict
from main_model.significance import clark_west, diebold_mariano, holm
from project import load_config, path, save_json

MODELS = {"lstm": "reference", "tdnn": "tdnn"}          # rolling name -> experiments.py variant
SEEN_YEARS = {2025, 2026}


def out(cfg: dict, *parts):
    f = path(cfg, "results_dir", "rolling", *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def year_cfg(cfg: dict, model: str, year: int) -> dict:
    c = copy.deepcopy(variant_cfg(cfg, MODELS[model]))
    c["split"]["train_end"] = f"{year - 2}-12-31"
    c["split"]["val_end"] = f"{year - 1}-12-31"
    return c


def year_data(c: dict, year: int):
    """Data for one refit: test = origins in `year` only; satellite inputs switched off."""
    d = prepare(c)
    test = d.splits["test"]
    d.splits["test"] = test[d.dates[test].year == year]
    off = [d.short_cols.index(col) for col in SUPPLY_COLUMNS + [AVAILABLE_FLAG]]
    d.x_short[:, off] = 0.0
    return d


def run(cfg: dict, model: str, year: int, seed: int, device, force: bool) -> None:
    stem = f"{model}_y{year}_s{seed}"
    jf, pf = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.npz")
    if jf.exists() and pf.exists() and not force:
        print(f"[skip] {stem} already done")
        return
    c = year_cfg(cfg, model, year)
    d = year_data(c, year)
    ix = d.splits["test"]
    t0 = time.time()
    print(f"{stem}: train {len(d.splits['train'])}  val {len(d.splits['val'])}  test {len(ix)} origins", flush=True)
    net, history, best_epoch = fit(c, d, seed, device, stem)
    pred = predict(net, DataLoader(WindowDataset(d, "test", c), batch_size=256), device)
    np.savez(pf, dates=d.dates[ix].values.astype("datetime64[D]").astype(np.int64), base=d.price[ix],
             true=d.true_price[ix], ok=~np.isnan(d.y[ix]), pred_ret=d.returns(pred), horizons=np.array(d.horizons))
    save_json({"run": stem, "model": model, "year": year, "seed": seed, "best_epoch": best_epoch,
               "train_seconds": time.time() - t0, "history": history}, jf)
    print(f"{stem}: best epoch {best_epoch}  ({time.time() - t0:.0f}s)", flush=True)


def load(cfg: dict, model: str, year: int, seeds: list[int]) -> dict:
    z = [np.load(out(cfg, "predictions", f"{model}_y{year}_s{s}.npz")) for s in seeds]
    for other in z[1:]:
        assert np.array_equal(other["dates"], z[0]["dates"])
    return {"dates": z[0]["dates"], "base": z[0]["base"], "true": z[0]["true"], "ok": z[0]["ok"],
            "horizons": list(z[0]["horizons"]), "ret": np.mean([x["pred_ret"] for x in z], axis=0)}


def evaluate(cfg: dict, years: list[int], seeds: list[int]):
    by_year, pooled_parts = [], {}
    for year in years:
        L, T = load(cfg, "lstm", year, seeds), load(cfg, "tdnn", year, seeds)
        if not np.array_equal(L["dates"], T["dates"]):
            raise SystemExit(f"{year}: LSTM and TDNN test origins differ")
        rets = {"LSTM": L["ret"], "TDNN": T["ret"], "LSTM + TDNN": (L["ret"] + T["ret"]) / 2}
        for j, h in enumerate(L["horizons"]):
            ok = L["ok"][:, j]
            y, b = L["true"][ok, j], L["base"][ok]
            f = {k: b * np.exp(r[ok, j]) for k, r in rets.items()}
            f["Random walk"] = b
            mse_rw = np.mean((y - b) ** 2)
            row = {"year": year, "seen": year in SEEN_YEARS, "horizon": h, "n": int(ok.sum())}
            for k, p in f.items():
                row[f"rmse {k}"] = float(np.sqrt(np.mean((y - p) ** 2)))
                row[f"R2 {k}"] = float(1 - np.mean((y - p) ** 2) / mse_rw)
            row["combination beats LSTM"] = row["rmse LSTM + TDNN"] < row["rmse LSTM"]
            by_year.append(row)
            if year not in SEEN_YEARS:
                pooled_parts.setdefault(h, []).append((y, f))

    pooled = []
    for h, parts in pooled_parts.items():
        y = np.concatenate([p[0] for p in parts])
        f = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}
        mse_rw = np.mean((y - f["Random walk"]) ** 2)
        r = {"horizon": h, "years": len(parts), "n": len(y),
             **{f"rmse {k}": float(np.sqrt(np.mean((y - p) ** 2))) for k, p in f.items()},
             **{f"R2 {k}": float(1 - np.mean((y - p) ** 2) / mse_rw) for k, p in f.items() if k != "Random walk"}}
        dm = diebold_mariano(y, f["LSTM + TDNN"], f["LSTM"], h)
        r.update({"DM comb vs LSTM": dm["DM"], "p comb vs LSTM": dm["p_value"]})
        dm2 = diebold_mariano(y, f["LSTM + TDNN"], f["TDNN"], h)
        r.update({"DM comb vs TDNN": dm2["DM"], "p comb vs TDNN": dm2["p_value"]})
        cw = clark_west(y, f["Random walk"], f["LSTM + TDNN"], h)
        r.update({"CW comb vs RW": cw["CW"], "p CW comb vs RW": cw["CW_p_value"]})
        pooled.append(r)
    pooled = pd.DataFrame(pooled).sort_values("horizon")
    by_year = pd.DataFrame(by_year)
    pooled["p_holm comb vs LSTM"] = holm(pooled["p comb vs LSTM"].values)
    pooled["p_holm CW comb vs RW"] = holm(pooled["p CW comb vs RW"].values)
    clean = by_year[~by_year.seen]
    wins = clean.groupby("horizon")["combination beats LSTM"].agg(["sum", "count"])
    pooled = pooled.merge(wins.rename(columns={"sum": "years comb beats LSTM", "count": "years tested"}),
                          left_on="horizon", right_index=True)
    pooled["sign test p"] = [stats.binomtest(int(w), int(n), 0.5, alternative="greater").pvalue
                             for w, n in zip(pooled["years comb beats LSTM"], pooled["years tested"])]
    pooled["verified"] = ((pooled["years comb beats LSTM"] > pooled["years tested"] / 2)
                          & (pooled["p_holm comb vs LSTM"] < 0.05) & (pooled["p_holm CW comb vs RW"] < 0.05))
    return by_year, pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=list(range(2019, 2025)))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    device = get_device()
    if not args.eval_only:
        for year in args.years:
            for seed in args.seeds:
                for model in MODELS:
                    run(cfg, model, year, seed, device, args.force)

    by_year, pooled = evaluate(cfg, args.years, args.seeds)
    by_year.to_csv(out(cfg, "by_year.csv"), index=False)
    pooled.to_csv(out(cfg, "pooled.csv"), index=False)
    ycols = ["year", "seen", "horizon", "n", "rmse LSTM", "rmse TDNN", "rmse LSTM + TDNN", "rmse Random walk",
             "combination beats LSTM"]
    pcols = ["horizon", "years", "n", "rmse LSTM", "rmse TDNN", "rmse LSTM + TDNN", "rmse Random walk",
             "R2 LSTM + TDNN", "years comb beats LSTM", "sign test p", "DM comb vs LSTM", "p comb vs LSTM",
             "p_holm comb vs LSTM", "p comb vs TDNN", "p_holm CW comb vs RW", "verified"]
    with open(out(cfg, "summary.md"), "w") as fh:
        fh.write(f"Rolling test of the 50/50 LSTM + TDNN combination; seeds {args.seeds}; test years {args.years}. "
                 "Plan and success rule fixed in main_model/rolling_test.py before running. Satellite inputs off.\n\n")
        fh.write("Pooled over the unseen test years:\n\n" + pooled[pcols].round(4).to_markdown(index=False) + "\n\n")
        fh.write("By year:\n\n" + by_year[ycols].round(4).to_markdown(index=False) + "\n")
    pd.set_option("display.width", 250)
    print(by_year[ycols].round(4).to_string(index=False))
    print(pooled[pcols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
