"""
Interactions between the exogenous inputs and WTI, and deeper networks, in our three best setups.

Variants (on top of each setup; GPR and Trends off)
  base         as in main_model/combo_experiments.py
  feat         interaction FEATURES: every exogenous input x WTI's own input (data.interactions)
  layer        interaction LAYER: long (macro) branch output x short (WTI + satellite supply) branch
               output, fused next to the two outputs (model.fusion.interaction: product)
  feat_layer   both
  deep         deeper networks: long LSTM 3 layers (was 2) / TDNN 11 conv layers (dilations 1..64
               then 1..8, was 7), short LSTM 2 layers (was 1), fusion MLP 2 hidden layers (was 1)
  deep_all     deep + feat + layer
Setups: supply_level, growth, in_level (main_model/transform_experiments.py). Each variant is
trained with an LSTM and with a TDNN long memory; the LSTM + TDNN combination is the 50/50 average
of their forecast log returns (Constantine's last model, main_model/ensemble_eval.py).

Performance index: price RMSE in USD/bbl. Choose on validation (2025); test (2026) reported alongside.
Constantine's published LSTM + TDNN (results/experiments/ensemble_metrics.csv, same origins, same
RMSE) is the reference row.

Outputs (Code/results/arch_experiments/)
  runs/{setup}_{variant}_{arch}_s{seed}.json, predictions/...npz, metrics.csv, summary.md

Usage (from Code/):
    python -u -m main_model.arch_experiments                    # 3 setups x 6 variants x 2 archs x 3 seeds
    python -u -m main_model.arch_experiments --setups supply_level --variants base deep
    python -u -m main_model.arch_experiments --eval-only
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

SETUP_NAMES = ["supply_level", "growth", "in_level"]
ARCHS = ("lstm", "tdnn")
COMBO = "LSTM + TDNN"
FEAT = {"data.interactions": True}
LAYER = {"model.fusion.interaction": "product"}
DEEP = {"model.long_memory.num_layers": 3,
        "model.long_memory.tdnn.dilations": [1, 2, 4, 8, 16, 32, 64, 1, 2, 4, 8],
        "model.short_memory.num_layers": 2,
        "model.fusion.num_layers": 2}
VARIANTS = {
    "base": ("Base", {}),
    "feat": ("Interaction features", FEAT),
    "layer": ("Interaction layer", LAYER),
    "feat_layer": ("Interaction features + layer", {**FEAT, **LAYER}),
    "deep": ("Deeper", DEEP),
    "deep_all": ("Deeper + interaction features + layer", {**DEEP, **FEAT, **LAYER}),
}
REF = ("Constantine's last (his setup)", COMBO)


def out(cfg: dict, *parts):
    f = path(cfg, "results_dir", "arch_experiments", *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def run_cfg(cfg: dict, setup: str, variant: str, arch: str) -> dict:
    c = setup_cfg(cfg, setup)                           # GPR off, Trends off, the setup's transformations
    c["model"]["long_memory"]["type"] = arch
    c["model"]["chart"]["enabled"] = False
    for dotted, value in VARIANTS[variant][1].items():
        node = c
        *keys, last = dotted.split(".")
        for k in keys:
            node = node.setdefault(k, {})
        node[last] = value
    return c


def run(cfg: dict, setup: str, variant: str, arch: str, seed: int, data, device, force: bool) -> None:
    stem = f"{setup}_{variant}_{arch}_s{seed}"
    jf, pf = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.npz")
    if jf.exists() and pf.exists() and not force:
        print(f"[skip] {stem} already done")
        return
    rcfg = run_cfg(cfg, setup, variant, arch)
    t0 = time.time()
    net, history, best_epoch = fit(rcfg, data, seed, device, stem)
    preds = {k: predict(net, DataLoader(WindowDataset(data, k, rcfg), batch_size=256), device) for k in ("val", "test")}
    np.savez(pf, **preds)
    m_val, m_test = (price_metrics(data, k, preds[k]) for k in ("val", "test"))
    save_json({"run": stem, "setup": setup, "variant": variant, "arch": arch, "seed": seed,
               "overrides": VARIANTS[variant][1], "best_epoch": best_epoch,
               "n_params": sum(p.numel() for p in net.parameters()), "train_seconds": time.time() - t0,
               "long_cols": data.long_cols, "short_cols": data.short_cols,
               "val": m_val.to_dict("records"), "test": m_test.to_dict("records"), "history": history}, jf)
    print(f"{stem}: best epoch {best_epoch}, val RMSE "
          + ", ".join(f"h{h} {r:.3f}" for h, r in zip(m_val.horizon, m_val.rmse_usd)) + f"  ({time.time() - t0:.0f}s)",
          flush=True)


def evaluate(cfg: dict, datas: dict, setups: list[str], variants: list[str], seeds: list[int]) -> pd.DataFrame:
    rows = []
    any_data = next(iter(datas.values()))
    for split in ("val", "test"):
        idx = any_data.splits[split]
        for setup in setups:
            for variant in variants:
                d = datas[(setup, variant)]
                ret = {}
                for arch in ARCHS:
                    ys = np.mean([np.load(out(cfg, "predictions", f"{setup}_{variant}_{arch}_s{s}.npz"))[split]
                                  for s in seeds], axis=0)
                    ret[arch.upper()] = d.returns(ys)
                ret[COMBO] = (ret["LSTM"] + ret["TDNN"]) / 2
                for name, r in ret.items():
                    for x in usd_metrics(d, split, d.price[idx, None] * np.exp(r)).to_dict("records"):
                        rows.append({"split": split, "setup": SETUPS[setup][0], "variant": VARIANTS[variant][0],
                                     "model": name, "horizon": x["horizon"], "rmse_usd": x["rmse_usd"]})
        rw = usd_metrics(any_data, split, np.repeat(any_data.price[idx, None], len(any_data.horizons), axis=1))
        for x in rw.to_dict("records"):
            rows.append({"split": split, "setup": "-", "variant": "-", "model": "Random walk",
                         "horizon": x["horizon"], "rmse_usd": x["rmse_usd"]})
    c_file = path(cfg, "results_dir", "experiments", "ensemble_metrics.csv")
    if c_file.exists():
        c = pd.read_csv(c_file)
        for x in c[c.model == COMBO].itertuples():
            rows.append({"split": x.split, "setup": REF[0], "variant": "-", "model": COMBO,
                         "horizon": x.horizon, "rmse_usd": x.rmse_usd})
    return pd.DataFrame(rows)


def summary(cfg: dict, m: pd.DataFrame, seeds: list[int]) -> str:
    lines = ["# Interactions and depth in our three best setups: price RMSE (USD/bbl)", "",
             f"Seeds {seeds}, forecasts averaged over seeds; LSTM + TDNN = 50/50 average of the two log-return "
             "forecasts. Lower is better. Rerun noise on a mean RMSE: about +-1%.", ""]
    for split in ("val", "test"):
        t = m[m.split == split].pivot_table(index=["setup", "variant", "model"], columns="horizon",
                                            values="rmse_usd", sort=False)
        t["mean"] = t.mean(axis=1)
        ref = t.loc[(REF[0], "-", COMBO), "mean"] if (REF[0], "-", COMBO) in t.index else np.nan
        base = {k: t.loc[(k[0], "Base", k[2]), "mean"] if (k[0], "Base", k[2]) in t.index else np.nan for k in t.index}
        t["vs same setup base"] = [f"{100 * (t.loc[k, 'mean'] / base[k] - 1):+.1f}%" if np.isfinite(base[k]) else ""
                                   for k in t.index]
        t["vs Constantine's last"] = [f"{100 * (v / ref - 1):+.1f}%" for v in t["mean"]]
        t.columns = [f"h={c}" if isinstance(c, (int, np.integer)) else c for c in t.columns]
        if split == "val":
            t = t.sort_values("mean")
            b = t.index[0]
            lines += [f"Best on validation (mean over horizons): **{b[2]} | {b[0]} | {b[1]}** ({t['mean'].iloc[0]:.3f}).", ""]
        lines += [f"## {'Validation 2025' if split == 'val' else 'Test 2026'}", "", t.round(3).to_markdown(), ""]
    text = "\n".join(lines)
    out(cfg, "summary.md").write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setups", nargs="+", default=SETUP_NAMES, choices=list(SETUPS))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if any(SETUPS[s][3] != "growth" for s in args.setups):
        raise SystemExit("the LSTM + TDNN combination averages log returns: every setup must predict growth")

    cfg = load_config()
    device = get_device()
    datas = {(s, v): prepare(run_cfg(cfg, s, v, "tdnn")) for s in args.setups for v in args.variants}
    ref = next(iter(datas.values()))
    for key, d in datas.items():
        if any(not np.array_equal(d.splits[k], ref.splits[k]) for k in ref.splits):
            raise SystemExit(f"{key}: origins differ; the comparison would not be fair")
    if not args.eval_only:
        for seed in args.seeds:
            for s in args.setups:
                for v in args.variants:
                    for arch in ARCHS:
                        run(cfg, s, v, arch, seed, datas[(s, v)], device, args.force)

    m = evaluate(cfg, datas, args.setups, args.variants, args.seeds)
    m.to_csv(out(cfg, "metrics.csv"), index=False)
    print(summary(cfg, m, args.seeds))


if __name__ == "__main__":
    main()
