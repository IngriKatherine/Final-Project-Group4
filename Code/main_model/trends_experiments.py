"""
Do the Google Trends inputs lower the price RMSE of the best models, and with which delay?

Models: the three best setups on validation RMSE in main_model/transform_experiments.py (GPR off,
since the Geopolitical Risk index did not help):
  supply_level  growth model, Hormuz supply inputs in levels
  growth        growth model (every input a growth, predicts growth -> level)
  in_level      inputs in levels, predicts growth -> level
Trends (data.trends.keywords, 8 weekly series, as growths) are added to the short memory with
delay d: the week starting Sunday S is used from S + 7 + d days. d = 2 is as soon as Google has
published the finished week; 9, 16, 23, 30 add one to four weeks. Each model is also run without
Trends (its baseline).

Performance index: price RMSE in USD/bbl. Training loop of main_model/train.py (chart_ablation.fit),
same origins for every setup, forecasts averaged over seeds. Choose on validation (2025); test (2026)
reported alongside. Re-running an identical setup moves the mean validation RMSE by about +-1%
(GPU non-determinism), so smaller differences are noise.

Outputs (Code/results/trends_experiments/)
  runs/{model}_{trends}_s{seed}.json, predictions/{model}_{trends}_s{seed}.npz
  metrics.csv, summary.md, lag_grid.png

Usage (from Code/):
    python -u -m main_model.trends_experiments                 # 3 models x 6 setups x seeds 0 1 2
    python -u -m main_model.trends_experiments --lags 2 16 --models growth
    python -u -m main_model.trends_experiments --eval-only
"""
from __future__ import annotations

import argparse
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
from main_model.transform_experiments import SETUPS, setup_cfg
from project import load_config, path, save_json

MODELS = ["supply_level", "growth", "in_level"]
LAGS = [2, 9, 16, 23, 30]
NONE = "none"


def out(cfg: dict, *parts):
    f = path(cfg, "results_dir", "trends_experiments", *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def trends_key(lag: int | None) -> str:
    return NONE if lag is None else f"tr{lag}"


def run_cfg(cfg: dict, model: str, lag: int | None) -> dict:
    c = setup_cfg(cfg, model)                      # GPR off, Trends off, the model's transformations
    if lag is not None:
        c["data"]["trends"].update(enabled=True, lag_days=lag)
        c["data"]["inputs"]["trends"] = "growth"
    return c


def label(model: str, lag: int | None) -> str:
    return f"{SETUPS[model][0]} | " + ("no Trends" if lag is None else f"Trends, delay +{lag}d")


def run(cfg: dict, model: str, lag, seed: int, data, device, force: bool) -> None:
    stem = f"{model}_{trends_key(lag)}_s{seed}"
    jf, pf = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.npz")
    if jf.exists() and pf.exists() and not force:
        print(f"[skip] {stem} already done")
        return
    rcfg = run_cfg(cfg, model, lag)
    t0 = time.time()
    net, history, best_epoch = fit(rcfg, data, seed, device, stem)
    preds = {k: predict(net, DataLoader(WindowDataset(data, k, rcfg), batch_size=256), device) for k in ("val", "test")}
    np.savez(pf, **preds)
    m_val, m_test = (price_metrics(data, k, preds[k]) for k in ("val", "test"))
    save_json({"run": stem, "model": model, "trends_lag_days": lag, "seed": seed, "best_epoch": best_epoch,
               "train_seconds": time.time() - t0, "short_cols": data.short_cols,
               "val": m_val.to_dict("records"), "test": m_test.to_dict("records"), "history": history}, jf)
    print(f"{stem}: best epoch {best_epoch}, val RMSE "
          + ", ".join(f"h{h} {r:.3f}" for h, r in zip(m_val.horizon, m_val.rmse_usd)) + f"  ({time.time() - t0:.0f}s)",
          flush=True)


def evaluate(cfg: dict, datas: dict, seeds: list[int]) -> pd.DataFrame:
    rows = []
    any_data = next(iter(datas.values()))
    for split in ("val", "test"):
        idx = any_data.splits[split]
        rw = usd_metrics(any_data, split, np.repeat(any_data.price[idx, None], len(any_data.horizons), axis=1))
        for r in rw.to_dict("records"):
            rows.append({"split": split, "model": "rw", "trends": NONE, "label": "Random walk",
                         "horizon": r["horizon"], "rmse_usd": r["rmse_usd"]})
        for (model, lag), d in datas.items():
            per_seed = [np.load(out(cfg, "predictions", f"{model}_{trends_key(lag)}_s{s}.npz"))[split] for s in seeds]
            m = price_metrics(d, split, np.mean(per_seed, axis=0))
            sd = pd.DataFrame([price_metrics(d, split, p).rmse_usd.values for p in per_seed]).std().values
            for r, e in zip(m.to_dict("records"), sd):
                rows.append({"split": split, "model": model, "trends": trends_key(lag), "label": label(model, lag),
                             "horizon": r["horizon"], "rmse_usd": r["rmse_usd"], "seed_rmse_std": e})
    m = pd.DataFrame(rows)
    base = m[m.trends == NONE].set_index(["split", "model", "horizon"]).rmse_usd
    m["vs_no_trends_pct"] = [100 * (r.rmse_usd / base[(r.split, r.model, r.horizon)] - 1) for r in m.itertuples()]
    return m


def figure(cfg: dict, m: pd.DataFrame, models: list[str], lags: list[int]) -> None:
    colors = {"supply_level": "#1D9E75", "growth": "#4a6fa5", "in_level": "#d08c3a"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        mean = m[m.split == split].groupby(["model", "trends"]).rmse_usd.mean()
        for model in models:
            base = mean[(model, NONE)]
            ax.plot(lags, [100 * (mean[(model, trends_key(k))] / base - 1) for k in lags], "o-", ms=5,
                    color=colors.get(model, "#888780"), label=SETUPS[model][0])
        ax.axhline(0, color="black", lw=0.8, label="same model, no Trends")
        ax.axhspan(-1, 1, color="#bbbbbb", alpha=0.3, label="rerun noise (+-1%)")
        ax.set_xticks(lags, [f"+{k}d" for k in lags])
        ax.set_xlabel("Trends delay after the week ends")
        ax.set_title("validation 2025" if split == "val" else "test 2026", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean price RMSE vs no Trends (%)\nbelow 0 = Trends help")
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Google Trends inputs in the three best models (seed-averaged, mean over horizons)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out(cfg, "lag_grid.png"), dpi=150)
    plt.close(fig)


def summary(cfg: dict, m: pd.DataFrame, seeds: list[int]) -> str:
    lines = ["# Google Trends in the three best models: price RMSE (USD/bbl)", "",
             f"Seeds {seeds}, forecasts averaged over seeds, lower is better. GPR off. Trends as weekly growths, "
             "used from the Sunday after the week + the delay. Rerun noise on the mean validation RMSE: about +-1%.", ""]
    for split in ("val", "test"):
        t = m[(m.split == split) & (m.model != "rw")].pivot_table(index="label", columns="horizon", values="rmse_usd",
                                                                  sort=False)
        t["mean"] = t.mean(axis=1)
        base = {lab: t.loc[lab.split(" | ")[0] + " | no Trends", "mean"] for lab in t.index}
        t["mean vs no Trends"] = [f"{100 * (t.loc[lab, 'mean'] / base[lab] - 1):+.1f}%" for lab in t.index]
        t.columns = [f"h={c}" if isinstance(c, (int, np.integer)) else c for c in t.columns]
        if split == "val":
            t = t.sort_values("mean")
            lines += [f"Best on validation (mean over horizons): **{t.index[0]}** ({t['mean'].iloc[0]:.3f}).", ""]
        rw = m[(m.split == split) & (m.model == "rw")].rmse_usd
        lines += [f"## {'Validation 2025' if split == 'val' else 'Test 2026'}", "", t.round(3).to_markdown(), "",
                  "Random walk: " + ", ".join(f"h={h} {v:.3f}" for h, v in
                                             zip(m[(m.split == split) & (m.model == "rw")].horizon, rw))
                  + f", mean {rw.mean():.3f}", ""]
    text = "\n".join(lines)
    out(cfg, "summary.md").write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=list(SETUPS))
    ap.add_argument("--lags", nargs="+", type=int, default=LAGS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    device = get_device()
    grid = [(mdl, lag) for mdl in args.models for lag in [None] + args.lags]
    datas = {(mdl, lag): prepare(run_cfg(cfg, mdl, lag)) for mdl, lag in grid}
    ref = datas[grid[0]]
    for key, d in datas.items():
        if any(not np.array_equal(d.splits[k], ref.splits[k]) for k in ref.splits):
            raise SystemExit(f"{key}: origins differ; the comparison would not be fair")
    if not args.eval_only:
        for seed in args.seeds:
            for mdl, lag in grid:
                run(cfg, mdl, lag, seed, datas[(mdl, lag)], device, args.force)

    m = evaluate(cfg, datas, args.seeds)
    m.to_csv(out(cfg, "metrics.csv"), index=False)
    figure(cfg, m, args.models, args.lags)
    print(summary(cfg, m, args.seeds))


if __name__ == "__main__":
    main()
