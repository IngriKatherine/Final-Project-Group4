"""
Constantine's LSTM + TDNN combination applied to our three best setups.

For each setup of main_model/transform_experiments.py (GPR and Trends off)
  supply_level  growth model, Hormuz supply inputs in levels
  growth        growth model (every input a growth)
  in_level      inputs in levels, predicts growth -> level
two networks are trained that differ only in the long-memory branch: LSTM (2 layers) and TDNN
(dilated 1-D convolutions). Each is averaged over seeds, and the combination is the 50/50 average of
the two forecast log returns (as in main_model/ensemble_eval.py), turned into a price with
P_hat[t+h] = P[t] * exp(g_hat).

Performance index: price RMSE in USD/bbl. Choose on validation (2025); test (2026) reported alongside.
Constantine's published results (results/experiments/ensemble_metrics.csv: LSTM, TDNN, LSTM + TDNN in
his setup) are added to the table; they were computed on the same origins with the same RMSE.

Outputs (Code/results/combo_experiments/)
  runs/{setup}_{arch}_s{seed}.json, predictions/{setup}_{arch}_s{seed}.npz
  metrics.csv, summary.md

Usage (from Code/):
    python -u -m main_model.combo_experiments                  # 3 setups x 2 architectures x seeds 0-5
    python -u -m main_model.combo_experiments --eval-only
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from main_model.chart_ablation import fit
from main_model.data import WindowDataset, prepare, price_metrics, usd_metrics
from main_model.model import get_device, predict
from main_model.transform_experiments import SETUPS, setup_cfg
from project import load_config, path, save_json

MODELS = ["supply_level", "growth", "in_level"]
ARCHS = ("lstm", "tdnn")
COMBO = "LSTM + TDNN"


def out(cfg: dict, *parts):
    f = path(cfg, "results_dir", "combo_experiments", *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def run_cfg(cfg: dict, model: str, arch: str) -> dict:
    c = setup_cfg(cfg, model)                       # GPR off, Trends off, the setup's transformations
    c["model"]["long_memory"]["type"] = arch
    c["model"]["chart"]["enabled"] = False
    return c


def run(cfg: dict, model: str, arch: str, seed: int, data, device, force: bool) -> None:
    stem = f"{model}_{arch}_s{seed}"
    jf, pf = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.npz")
    if jf.exists() and pf.exists() and not force:
        print(f"[skip] {stem} already done")
        return
    rcfg = run_cfg(cfg, model, arch)
    t0 = time.time()
    net, history, best_epoch = fit(rcfg, data, seed, device, stem)
    preds = {k: predict(net, DataLoader(WindowDataset(data, k, rcfg), batch_size=256), device) for k in ("val", "test")}
    np.savez(pf, **preds)
    m_val, m_test = (price_metrics(data, k, preds[k]) for k in ("val", "test"))
    save_json({"run": stem, "setup": model, "arch": arch, "seed": seed, "best_epoch": best_epoch,
               "n_params": sum(p.numel() for p in net.parameters()), "train_seconds": time.time() - t0,
               "val": m_val.to_dict("records"), "test": m_test.to_dict("records"), "history": history}, jf)
    print(f"{stem}: best epoch {best_epoch}, val RMSE "
          + ", ".join(f"h{h} {r:.3f}" for h, r in zip(m_val.horizon, m_val.rmse_usd)) + f"  ({time.time() - t0:.0f}s)",
          flush=True)


def evaluate(cfg: dict, datas: dict, models: list[str], seeds: list[int]) -> pd.DataFrame:
    rows = []
    any_data = next(iter(datas.values()))
    for split in ("val", "test"):
        idx = any_data.splits[split]
        for model in models:
            d = datas[model]
            ret = {}
            for arch in ARCHS:
                ys = np.mean([np.load(out(cfg, "predictions", f"{model}_{arch}_s{s}.npz"))[split] for s in seeds], axis=0)
                ret[arch.upper()] = d.returns(ys)
            ret[COMBO] = (ret["LSTM"] + ret["TDNN"]) / 2
            for name, r in ret.items():
                m = usd_metrics(d, split, d.price[idx, None] * np.exp(r))
                for x in m.to_dict("records"):
                    rows.append({"split": split, "source": "ours", "setup": SETUPS[model][0], "model": name,
                                 "horizon": x["horizon"], "n": x["n"], "rmse_usd": x["rmse_usd"]})
        rw = usd_metrics(any_data, split, np.repeat(any_data.price[idx, None], len(any_data.horizons), axis=1))
        for x in rw.to_dict("records"):
            rows.append({"split": split, "source": "benchmark", "setup": "-", "model": "Random walk",
                         "horizon": x["horizon"], "n": x["n"], "rmse_usd": x["rmse_usd"]})
    c_file = path(cfg, "results_dir", "experiments", "ensemble_metrics.csv")
    if c_file.exists():                              # Constantine's published results, same origins
        c = pd.read_csv(c_file)
        for x in c[c.model.isin(["LSTM", "TDNN", COMBO])].itertuples():
            rows.append({"split": x.split, "source": "Constantine", "setup": "Constantine's setup (supply levels, no cap)",
                         "model": x.model, "horizon": x.horizon, "n": x.n, "rmse_usd": x.rmse_usd})
    return pd.DataFrame(rows)


def summary(cfg: dict, m: pd.DataFrame, seeds: list[int]) -> str:
    lines = ["# LSTM + TDNN combination on our three best setups: price RMSE (USD/bbl)", "",
             f"Seeds {seeds} per architecture, forecasts averaged over seeds; combination = 50/50 average of the "
             "LSTM and TDNN log returns. Lower is better. Reference = Constantine's LSTM + TDNN (his last model).", ""]
    for split in ("val", "test"):
        s = m[m.split == split]
        t = s.pivot_table(index=["setup", "model"], columns="horizon", values="rmse_usd", sort=False)
        t["mean"] = t.mean(axis=1)
        ref = t.loc[("Constantine's setup (supply levels, no cap)", COMBO), "mean"] \
            if ("Constantine's setup (supply levels, no cap)", COMBO) in t.index else np.nan
        t["vs Constantine's last"] = [f"{100 * (v / ref - 1):+.1f}%" for v in t["mean"]]
        t.columns = [f"h={c}" if isinstance(c, (int, np.integer)) else c for c in t.columns]
        if split == "val":
            t = t.sort_values("mean")
            best = t.index[0]
            lines += [f"Best on validation (mean over horizons): **{best[1]} | {best[0]}** ({t['mean'].iloc[0]:.3f}).", ""]
        lines += [f"## {'Validation 2025' if split == 'val' else 'Test 2026'}", "", t.round(3).to_markdown(), ""]
    text = "\n".join(lines)
    out(cfg, "summary.md").write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=list(SETUPS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    device = get_device()
    datas = {mdl: prepare(run_cfg(cfg, mdl, "tdnn")) for mdl in args.models}   # same data for both architectures
    if cfg["data"]["target_transform"] != "growth" or any(SETUPS[mdl][3] != "growth" for mdl in args.models):
        raise SystemExit("the combination averages log returns: every setup must predict growth")
    ref = next(iter(datas.values()))
    for mdl, d in datas.items():
        if any(not np.array_equal(d.splits[k], ref.splits[k]) for k in ref.splits):
            raise SystemExit(f"{mdl}: origins differ; the comparison would not be fair")
    if not args.eval_only:
        for seed in args.seeds:
            for mdl in args.models:
                for arch in ARCHS:
                    run(cfg, mdl, arch, seed, datas[mdl], device, args.force)

    m = evaluate(cfg, datas, args.models, args.seeds)
    m.to_csv(out(cfg, "metrics.csv"), index=False)
    print(summary(cfg, m, args.seeds))


if __name__ == "__main__":
    main()
