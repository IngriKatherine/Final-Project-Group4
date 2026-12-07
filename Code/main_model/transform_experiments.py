"""
Levels vs growths: which transformation of the inputs and of the target gives the lower price RMSE?

Setups (every other setting as in config.yaml: TDNN long memory, no chart, input cap; GPR off so
the comparison is about the transformations only; GPR is studied in gpr_experiments.py)
  growth        inputs growth, predicts growth; last step P_hat[t+h] = P[t] * exp(g_hat)  (baseline)
  levels        inputs level,  predicts the price level directly                          (model in levels)
  in_level      inputs level,  predicts growth -> level                 (isolates the input transformation)
  out_level     inputs growth, predicts the price level directly        (isolates the target transformation)
  market_level  growth model with only the FRED / Yahoo / WTI inputs in levels
  supply_level  growth model with only the Hormuz supply inputs in levels
P[t] is the last observed price at the forecast origin: for h = 1 it is the value one day before the
target date; for h = 5 and 20 the days in between are not known yet when the forecast is made.

Performance index: RMSE of the price in USD/bbl (training.performance_index), the same for every setup
whatever it predicts. Each setup is trained with the loop of main_model/train.py (chart_ablation.fit)
on the same origins; forecasts are averaged over seeds. Choose on validation (2025); test (2026) is
reported alongside.

Outputs (Code/results/transform_experiments/)
  runs/{setup}_s{seed}.json, predictions/{setup}_s{seed}.npz
  metrics.csv, report.md, rmse_vs_growth.png

Usage (from Code/):
    python -u -m main_model.transform_experiments              # 6 setups x seeds 0 1 2
    python -u -m main_model.transform_experiments --eval-only
"""
from __future__ import annotations

import argparse
import copy
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from main_model.chart_ablation import fit
from main_model.data import WindowDataset, prepare, price_metrics, usd_metrics
from main_model.model import get_device, predict
from project import load_config, path, save_json

BASE = "growth"
SETUPS = {   # name: (label, inputs.market, inputs.supply, target_transform)
    "growth": ("Growth model (inputs growth, predicts growth -> level)", "growth", "growth", "growth"),
    "levels": ("Levels model (inputs level, predicts level)", "level", "level", "level"),
    "in_level": ("Inputs level, predicts growth -> level", "level", "level", "growth"),
    "out_level": ("Inputs growth, predicts level", "growth", "growth", "level"),
    "market_level": ("Growth model, market inputs in levels", "level", "growth", "growth"),
    "supply_level": ("Growth model, supply inputs in levels", "growth", "level", "growth"),
}


def out(cfg: dict, *parts):
    f = path(cfg, "results_dir", "transform_experiments", *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def setup_cfg(cfg: dict, s: str) -> dict:
    _, market, supply, target = SETUPS[s]
    c = copy.deepcopy(cfg)
    c["data"]["gpr"]["enabled"] = False
    c["data"]["trends"]["enabled"] = False
    c["data"].setdefault("inputs", {}).update(market=market, supply=supply)
    c["data"]["target_transform"] = target
    return c


def run(cfg: dict, s: str, seed: int, data, device, force: bool) -> None:
    stem = f"{s}_s{seed}"
    jf, pf = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.npz")
    if jf.exists() and pf.exists() and not force:
        print(f"[skip] {stem} already done")
        return
    scfg = setup_cfg(cfg, s)
    t0 = time.time()
    model, history, best_epoch = fit(scfg, data, seed, device, stem)
    preds = {k: predict(model, DataLoader(WindowDataset(data, k, scfg), batch_size=256), device) for k in ("val", "test")}
    np.savez(pf, **preds)
    m_val, m_test = (price_metrics(data, k, preds[k]) for k in ("val", "test"))
    save_json({"run": stem, "setup": s, "data": {k: scfg["data"][k] for k in ("inputs", "target_transform")},
               "seed": seed, "best_epoch": best_epoch, "train_seconds": time.time() - t0,
               "long_cols": data.long_cols, "short_cols": data.short_cols,
               "val": m_val.to_dict("records"), "test": m_test.to_dict("records"), "history": history}, jf)
    print(f"{stem}: best epoch {best_epoch}, val RMSE "
          + ", ".join(f"h{h} {r:.3f}" for h, r in zip(m_val.horizon, m_val.rmse_usd)) + f"  ({time.time() - t0:.0f}s)",
          flush=True)


def evaluate(cfg: dict, datas: dict, setups: list[str], seeds: list[int]) -> pd.DataFrame:
    ref = datas[BASE]
    rows = []
    for split in ("val", "test"):
        idx = ref.splits[split]
        for s in setups + ["rw"]:
            if s == "rw":                                  # no-change forecast: P_hat[t+h] = P[t]
                m, sd = usd_metrics(ref, split, np.repeat(ref.price[idx, None], len(ref.horizons), axis=1)), None
            else:
                d = datas[s]
                per_seed = [np.load(out(cfg, "predictions", f"{s}_s{k}.npz"))[split] for k in seeds]
                m = price_metrics(d, split, np.mean(per_seed, axis=0))
                sd = pd.DataFrame([price_metrics(d, split, p).rmse_usd.values for p in per_seed]).std().values
            for j, r in enumerate(m.to_dict("records")):
                rows.append({"split": split, "setup": s, "model": "Random walk" if s == "rw" else SETUPS[s][0],
                             "horizon": r["horizon"], "n": r["n"], "rmse_usd": r["rmse_usd"],
                             "seed_rmse_std": np.nan if sd is None else sd[j]})
    m = pd.DataFrame(rows)
    base = m[m.setup == BASE].set_index(["split", "horizon"]).rmse_usd
    m["vs_growth_pct"] = [100 * (r.rmse_usd / base[(r.split, r.horizon)] - 1) for r in m.itertuples()]
    return m


def figure(cfg: dict, m: pd.DataFrame, setups: list[str], horizons: list[int]) -> None:
    others = [s for s in setups if s != BASE] + ["rw"]
    colors = ["#993556", "#d08c3a", "#4a6fa5", "#1D9E75", "#7a5fa8", "#888780"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        x = np.arange(len(horizons))
        w = 0.8 / len(others)
        for k, s in enumerate(others):
            v = m[(m.split == split) & (m.setup == s)].set_index("horizon").vs_growth_pct.reindex(horizons)
            ax.bar(x + (k - (len(others) - 1) / 2) * w, v.values, w, color=colors[k % len(colors)],
                   label="Random walk" if s == "rw" else SETUPS[s][0])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, [f"h = {h}" for h in horizons])
        ax.set_title(f"{'validation 2025' if split == 'val' else 'test 2026'}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("RMSE vs growth model (%)\nabove 0 = worse")
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Price RMSE of each transformation relative to the growth model (seed-averaged)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out(cfg, "rmse_vs_growth.png"), dpi=150)
    plt.close(fig)


def report(cfg: dict, m: pd.DataFrame, setups: list[str], seeds: list[int]) -> str:
    def table(split):
        t = m[m.split == split].pivot_table(index="model", columns="horizon", values="rmse_usd", sort=False)
        t["mean"] = t.mean(axis=1)
        g = t.loc[SETUPS[BASE][0], "mean"]
        t["mean vs growth"] = [f"{100 * (v / g - 1):+.1f}%" for v in t["mean"]]
        t.columns = [f"h={c}" if isinstance(c, (int, np.integer)) else c for c in t.columns]
        return t.round(3).to_markdown()

    val = m[(m.split == "val") & (m.setup != "rw")].groupby("setup").rmse_usd.mean().sort_values()
    lines = [
        "# Levels vs growths: price RMSE (USD/bbl)", "",
        f"Seeds {seeds}, forecasts averaged over seeds. Lower is better. Every setup is scored on the price "
        "in USD/bbl; the growth setups convert their forecast with P_hat[t+h] = P[t] * exp(g_hat), P[t] being "
        "the last observed price at the forecast origin. GPR is off here (see gpr_experiments).", "",
        f"Best on validation (mean over horizons): **{SETUPS[val.index[0]][0]}**.", "",
        "## Validation 2025", "", table("val"), "",
        "## Test 2026", "", table("test"), "",
        "Random walk = no-change forecast P_hat[t+h] = P[t].",
    ]
    text = "\n".join(lines)
    out(cfg, "report.md").write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setups", nargs="+", default=list(SETUPS), choices=list(SETUPS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    setups = [BASE] + [s for s in args.setups if s != BASE]

    cfg = load_config()
    device = get_device()
    datas = {s: prepare(setup_cfg(cfg, s)) for s in setups}
    ref = datas[BASE]
    for s, d in datas.items():
        if any(not np.array_equal(d.splits[k], ref.splits[k]) for k in ref.splits):
            raise SystemExit(f"{s}: origins differ from the growth model; the comparison would not be fair")
    if not args.eval_only:
        for seed in args.seeds:
            for s in setups:
                run(cfg, s, seed, datas[s], device, args.force)

    m = evaluate(cfg, datas, setups, args.seeds)
    m.to_csv(out(cfg, "metrics.csv"), index=False)
    figure(cfg, m, setups, ref.horizons)
    print(report(cfg, m, setups, args.seeds))


if __name__ == "__main__":
    main()
