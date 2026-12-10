"""
Does the Geopolitical Risk index (GPR) help the main model, and with which delay and weekend handling?

Grid (every other setting as in config.yaml: TDNN long memory, daily growths, input cap, no chart)
  none          no GPR inputs: the baseline
  mean_l{k}     GPR delayed k calendar days, k = 1..10; Monday = mean of Sat, Sun and Mon
  raw_l{k}      GPR delayed k calendar days, k = 1..10; every business day keeps its own value,
                weekend days are not averaged in (raw daily attention, a proxy for speculation)
The model's short-memory LSTM already reads the last 20 trading days of each input, so k is the
first day the model may see, not the only one.
--gpr-transform sets how the GPR enters: growth (daily log1p growth, default) or level (the index).

Performance index: price RMSE in USD/bbl. Every run uses the training loop of main_model/train.py
(chart_ablation.fit), the same origins and target scaling; forecasts are averaged over seeds.
Choose on validation (2025); test (2026) is reported alongside.

Outputs (Code/results/gpr_experiments/ for growth, gpr_experiments_level/ for level)
  runs/{variant}_s{seed}.json, predictions/{variant}_s{seed}.npz
  metrics.csv, summary.md, lag_grid.png

Usage (from Code/):
    python -u -m main_model.gpr_experiments                          # 21 setups x seeds 0 1 2
    python -u -m main_model.gpr_experiments --gpr-transform level
    python -u -m main_model.gpr_experiments --lags 1 5 10 --seeds 0
    python -u -m main_model.gpr_experiments --eval-only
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

BASE = "none"
WEEKENDS = ("mean", "raw")
FOLDER = {"growth": "gpr_experiments", "level": "gpr_experiments_level"}


def out(cfg: dict, *parts):
    f = path(cfg, "results_dir", FOLDER[cfg["data"]["inputs"]["gpr"]], *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def variants(lags: list[int]) -> list[str]:
    return [BASE] + [f"{w}_l{k}" for w in WEEKENDS for k in lags]


def parse(v: str) -> tuple[str, int]:
    w, k = v.split("_l")
    return w, int(k)


def variant_cfg(cfg: dict, v: str) -> dict:
    c = copy.deepcopy(cfg)
    c["data"]["trends"]["enabled"] = False       # GPR alone, as in the results already produced
    if v == BASE:
        c["data"]["gpr"]["enabled"] = False
    else:
        w, k = parse(v)
        c["data"]["gpr"].update(enabled=True, weekend=w, lag_days=k)
    return c


def label(v: str, tf: str = "") -> str:
    if v == BASE:
        return "No GPR"
    w, k = parse(v)
    return f"GPR {tf + ' ' if tf else ''}{w}, delay {k}d"


def run(cfg: dict, v: str, seed: int, data, device, force: bool) -> None:
    stem = f"{v}_s{seed}"
    jf, pf = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.npz")
    if jf.exists() and pf.exists() and not force:
        print(f"[skip] {stem} already done")
        return
    vcfg = variant_cfg(cfg, v)
    t0 = time.time()
    model, history, best_epoch = fit(vcfg, data, seed, device, stem)
    preds = {s: predict(model, DataLoader(WindowDataset(data, s, vcfg), batch_size=256), device) for s in ("val", "test")}
    np.savez(pf, **preds)
    m_val, m_test = (price_metrics(data, s, preds[s]) for s in ("val", "test"))
    save_json({"run": stem, "variant": v, "gpr": vcfg["data"]["gpr"], "seed": seed, "best_epoch": best_epoch,
               "train_seconds": time.time() - t0, "short_cols": data.short_cols,
               "val": m_val.to_dict("records"), "test": m_test.to_dict("records"), "history": history}, jf)
    print(f"{stem}: best epoch {best_epoch}, val RMSE "
          + ", ".join(f"h{h} {r:.3f}" for h, r in zip(m_val.horizon, m_val.rmse_usd)) + f"  ({time.time() - t0:.0f}s)",
          flush=True)


def evaluate(cfg: dict, datas: dict, vs: list[str], seeds: list[int]) -> pd.DataFrame:
    ref = datas[BASE]
    tf = cfg["data"]["inputs"]["gpr"]
    rows = []
    for split in ("val", "test"):
        idx = ref.splits[split]
        rw_rmse = usd_metrics(ref, split, np.repeat(ref.price[idx, None], len(ref.horizons), axis=1)) \
            .set_index("horizon").rmse_usd
        for h, r in rw_rmse.items():
            rows.append({"split": split, "variant": "rw", "model": "Random walk", "horizon": h, "rmse_usd": r})
        for v in vs:
            d = datas[v]
            per_seed = [np.load(out(cfg, "predictions", f"{v}_s{s}.npz"))[split] for s in seeds]
            m = price_metrics(d, split, np.mean(per_seed, axis=0))
            sd = pd.DataFrame([price_metrics(d, split, p).rmse_usd.values for p in per_seed]).std().values
            for r, e in zip(m.to_dict("records"), sd):
                rows.append({"split": split, "variant": v, "model": label(v, tf), "horizon": r["horizon"],
                             "n": r["n"], "rmse_usd": r["rmse_usd"], "seed_rmse_std": e})
    m = pd.DataFrame(rows)
    base = m[m.variant == BASE].set_index(["split", "horizon"]).rmse_usd
    m["vs_no_gpr_pct"] = [100 * (r.rmse_usd / base[(r.split, r.horizon)] - 1) for r in m.itertuples()]
    return m


def figure(cfg: dict, metrics: pd.DataFrame, lags: list[int], horizons: list[int]) -> None:
    colors = {"mean": "#4a6fa5", "raw": "#d08c3a"}
    fig, axes = plt.subplots(2, len(horizons), figsize=(4.2 * len(horizons), 6.5), sharex=True)
    for i, split in enumerate(("val", "test")):
        m = metrics[metrics.split == split].set_index(["variant", "horizon"])
        for j, h in enumerate(horizons):
            ax = axes[i, j]
            rw = m.loc[("rw", h), "rmse_usd"]
            for w in WEEKENDS:
                r = [m.loc[(f"{w}_l{k}", h), "rmse_usd"] / rw for k in lags]
                ax.plot(lags, r, "o-", ms=4, color=colors[w], label=f"GPR {w}")
            ax.axhline(m.loc[(BASE, h), "rmse_usd"] / rw, color="#444444", ls="--", lw=1, label="no GPR")
            ax.axhline(1.0, color="black", lw=0.6, ls=":", label="random walk")
            ax.set_title(f"{'validation 2025' if split == 'val' else 'test 2026'}, h = {h}", fontsize=9)
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel("RMSE / random-walk RMSE")
            if i == 1:
                ax.set_xlabel("GPR delay (calendar days)")
                ax.set_xticks(lags)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Geopolitical Risk inputs as {cfg['data']['inputs']['gpr']}: delay and weekend handling "
                 "(seed-averaged price RMSE; lower is better)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out(cfg, "lag_grid.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lags", nargs="+", type=int, default=list(range(1, 11)))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--gpr-transform", choices=["growth", "level"], default="growth")
    args = ap.parse_args()

    cfg = load_config()
    cfg["data"].setdefault("inputs", {})["gpr"] = args.gpr_transform
    device = get_device()
    vs = variants(args.lags)
    datas = {v: prepare(variant_cfg(cfg, v)) for v in vs}
    ref = datas[BASE]
    for v, d in datas.items():
        if any(not np.array_equal(d.splits[s], ref.splits[s]) for s in ref.splits):
            raise SystemExit(f"{v}: origins differ from the baseline; the comparison would not be fair")
    for s in ("train", "val", "test"):
        ix = ref.splits[s]
        print(f"{s:<5} {len(ix):>5} origins  {ref.dates[ix[0]].date()} .. {ref.dates[ix[-1]].date()}")
    if not args.eval_only:
        for seed in args.seeds:
            for v in vs:
                run(cfg, v, seed, datas[v], device, args.force)

    metrics = evaluate(cfg, datas, vs, args.seeds)
    metrics.to_csv(out(cfg, "metrics.csv"), index=False)
    figure(cfg, metrics, args.lags, ref.horizons)

    lines = [f"# GPR as {args.gpr_transform}: price RMSE (USD/bbl)", "",
             f"Seeds {args.seeds}; forecasts averaged over seeds. Base setup: config.yaml with the GPR switched as "
             "listed. Choose on validation (2025); test (2026) reported alongside. Lower is better.", ""]
    for split in ("val", "test"):
        t = metrics[metrics.split == split].pivot_table(index="model", columns="horizon", values="rmse_usd", sort=False)
        t["mean"] = t.mean(axis=1)
        t["mean vs no GPR"] = [f"{100 * (v / t.loc['No GPR', 'mean'] - 1):+.1f}%" for v in t["mean"]]
        t.columns = [f"h={c}" if isinstance(c, (int, np.integer)) else c for c in t.columns]
        if split == "val":
            t = t.sort_values("mean")
            lines += [f"Best on validation (mean over horizons): **{t.index[0]}**.", ""]
        lines += [f"## {'Validation 2025' if split == 'val' else 'Test 2026'}", "", t.round(3).to_markdown(), ""]
    out(cfg, "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:6]))
    print(f"saved {out(cfg, 'summary.md')}")


if __name__ == "__main__":
    main()
