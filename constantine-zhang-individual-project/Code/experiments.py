"""
Main-model variants against a common reference, several seeds, the same tests as chart_ablation.py.

Variants (config overrides on top of config.yaml; edit VARIANTS to add more):
  reference  chart branch off, as chosen by main_model/chart_ablation.py on validation
  ohlcv      reference + 4 daily numbers from the WTI futures OHLCV (range, close location, gap,
             volume change) in the short-memory branch: the chart's information as numbers
             instead of an image (main_model/data.py)
  tdnn       reference with the long-memory LSTM replaced by a time-delay neural network:
             1-D convolutions along time (main_model/model.py, TDNNEncoder)

Every variant uses the training loop of main_model/train.py (via chart_ablation.fit), the same
origins, split and target scaling; forecasts are averaged over seeds. Each variant is tested against
the reference (Diebold-Mariano; Clark-West too when it nests the reference, i.e. ohlcv) and against
the random walk, with a Holm correction over all variant-horizon pairs. As everywhere, choose on
VALIDATION (2025); 2026 has already been seen in earlier project work.

Outputs (Code/results/experiments/)
  runs/{variant}_s{seed}.json, predictions/{variant}_s{seed}.npz, models/{variant}_s{seed}.pt
  metrics.csv, tests.csv, summary.md, rmse_vs_rw.png

Usage (from Code/):
    python -m main_model.experiments                          # all variants, seeds 0 1 2
    python -m main_model.experiments --variants reference ohlcv
    python -m main_model.experiments --eval-only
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
import torch
from torch.utils.data import DataLoader

from main_model.chart_ablation import fit
from main_model.data import WindowDataset, prepare, price_metrics
from main_model.model import build_model, get_device, predict
from main_model.significance import clark_west, diebold_mariano, holm, pesaran_timmermann
from project import load_config, path, save_json

# Pinned to the setup these results were produced with (LSTM long memory, supply levels, no input
# cap, no GPR), so the saved results in Code/results/experiments and rolling/ still reproduce after
# config.yaml changed.
_BASE = {"model.chart.enabled": False, "model.long_memory.type": "lstm", "data.inputs.supply": "level",
         "data.input_clip": None, "data.gpr.enabled": False,
         "data.trends.enabled": False}
VARIANTS = {
    "reference": {**_BASE},
    "ohlcv": {**_BASE, "model.short_memory.ohlcv_features": True},
    "tdnn": {**_BASE, "model.long_memory.type": "tdnn"},
}
NESTS_REFERENCE = {"ohlcv": True, "tdnn": False}     # extra inputs nest the reference; a new branch does not
LABELS = {"reference": "Reference (no chart)", "ohlcv": "+ OHLCV numbers", "tdnn": "TDNN long memory",
          "rw": "Random walk"}
REFERENCE = "reference"


def out(cfg: dict, *parts):
    f = path(cfg, "results_dir", "experiments", *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def variant_cfg(cfg: dict, variant: str) -> dict:
    c = copy.deepcopy(cfg)
    for dotted, value in VARIANTS[variant].items():
        node = c
        *keys, last = dotted.split(".")
        for k in keys:
            node = node[k]
        node[last] = value
    return c


def run(cfg: dict, variant: str, seed: int, data, device, force: bool) -> None:
    stem = f"{variant}_s{seed}"
    jf, pf = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.npz")
    if jf.exists() and pf.exists() and not force:
        print(f"[skip] {stem} already done")
        return
    vcfg = variant_cfg(cfg, variant)
    t0 = time.time()
    print(f"{stem}: training ...", flush=True)
    model, history, best_epoch = fit(vcfg, data, seed, device, stem)
    preds = {s: predict(model, DataLoader(WindowDataset(data, s, vcfg), batch_size=256), device) for s in ("val", "test")}
    np.savez(pf, **preds)
    torch.save({"state_dict": model.state_dict(), "config": vcfg, "stats": data.stats, "epoch": best_epoch},
               out(cfg, "models", f"{stem}.pt"))
    m_val, m_test = (price_metrics(data, s, preds[s]) for s in ("val", "test"))
    n_params = sum(p.numel() for p in model.parameters())
    save_json({"run": stem, "variant": variant, "overrides": VARIANTS[variant], "seed": seed, "best_epoch": best_epoch,
               "n_params": n_params, "train_seconds": time.time() - t0, "short_cols": data.short_cols,
               "val": m_val.to_dict("records"), "test": m_test.to_dict("records"), "history": history}, jf)
    print(f"{stem}: {n_params:,} parameters, best epoch {best_epoch}, val RMSE {m_val.rmse_usd.mean():.3f}, test RMSE "
          + ", ".join(f"h{h} {r:.3f}" for h, r in zip(m_test.horizon, m_test.rmse_usd)) + f"  ({time.time() - t0:.0f}s)",
          flush=True)


def check_same_origins(datas: dict) -> None:
    ref = datas[REFERENCE]
    for v, d in datas.items():
        for s in ("train", "val", "test"):
            if not np.array_equal(d.splits[s], ref.splits[s]):
                raise SystemExit(f"{v}: {s} origins differ from the reference; the comparison would not be fair")


def evaluate(cfg: dict, datas: dict, variants: list[str], seeds: list[int]):
    ref = datas[REFERENCE]
    n_h = len(ref.horizons)
    rw_scaled = ((0.0 - np.asarray(ref.stats["y_mean"])) / np.asarray(ref.stats["y_std"])).astype(np.float32)
    rows, tests = [], []
    for split in ("val", "test"):
        idx = ref.splits[split]
        per_seed = {v: [np.load(out(cfg, "predictions", f"{v}_s{s}.npz"))[split] for s in seeds] for v in variants}
        rw_rmse = price_metrics(ref, split, np.tile(rw_scaled, (len(idx), 1))).set_index("horizon").rmse_usd
        price = {"rw": np.repeat(ref.price[idx, None], n_h, axis=1)}
        for v in variants + ["rw"]:
            d = datas.get(v, ref)
            ys = np.tile(rw_scaled, (len(idx), 1)) if v == "rw" else np.mean(per_seed[v], axis=0)
            m = price_metrics(d, split, ys)
            sd = (pd.DataFrame([price_metrics(d, split, p).rmse_usd.values for p in per_seed[v]]).std().values
                  if v != "rw" else np.full(n_h, np.nan))
            for r, s in zip(m.to_dict("records"), sd):
                rows.append({"split": split, "model": LABELS[v], **r, "dir_acc": np.nan if v == "rw" else r["dir_acc"],
                             "R2_oos_vs_RW": 1 - r["rmse_usd"] ** 2 / rw_rmse[r["horizon"]] ** 2, "seed_rmse_std": s})
            if v != "rw":
                price[v] = d.price[idx, None] * np.exp(d.returns(ys))

        for j, h in enumerate(ref.horizons):
            ok = ~np.isnan(ref.y[idx, j])
            y, b = ref.true_price[idx, j][ok], ref.price[idx][ok]
            f = {k: p[ok, j] for k, p in price.items()}
            for v in variants:
                if v != REFERENCE:
                    r = {"split": split, "horizon": h, "test": f"{LABELS[v]} vs reference", "primary": True,
                         **diebold_mariano(y, f[v], f[REFERENCE], h)}
                    if NESTS_REFERENCE.get(v):
                        r.update(clark_west(y, f[REFERENCE], f[v], h))
                    tests.append(r)
                tests.append({"split": split, "horizon": h, "test": f"{LABELS[v]} vs random walk", "primary": False,
                              **diebold_mariano(y, f[v], f["rw"], h), **clark_west(y, f["rw"], f[v], h)})
                step = np.arange(0, len(y), h)
                move = (y - b)[step]
                keep = move != 0
                tests.append({"split": split, "horizon": h, "test": f"direction (PT): {LABELS[v]}", "primary": False,
                              **pesaran_timmermann(move[keep], (f[v] - b)[step][keep])})
    metrics, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    tests["p_holm"] = np.nan
    for split in ("val", "test"):
        k = tests.primary & (tests.split == split)
        if k.any():
            tests.loc[k, "p_holm"] = holm(tests.loc[k, "p_value"].values)
    return metrics, tests


def figure(cfg: dict, datas: dict, variants: list[str], seeds: list[int]):
    ref = datas[REFERENCE]
    idx = ref.splits["test"]
    rw_scaled = ((0.0 - np.asarray(ref.stats["y_mean"])) / np.asarray(ref.stats["y_std"])).astype(np.float32)
    rw = price_metrics(ref, "test", np.tile(rw_scaled, (len(idx), 1))).rmse_usd.values
    colors = ["#888780", "#4a6fa5", "#d08c3a", "#1D9E75", "#993556"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(ref.horizons))
    width = 0.8 / len(variants)
    for k, v in enumerate(variants):
        ratios = np.array([price_metrics(datas[v], "test", np.load(out(cfg, "predictions", f"{v}_s{s}.npz"))["test"])
                           .rmse_usd.values / rw for s in seeds])
        xs, mean = x + (k - (len(variants) - 1) / 2) * width, ratios.mean(axis=0)
        ax.errorbar(xs, mean, yerr=[mean - ratios.min(axis=0), ratios.max(axis=0) - mean], fmt="o", ms=6,
                    color=colors[k % len(colors)], capsize=3, label=LABELS[v])
    ax.axhline(1.0, color="black", lw=0.8, ls="--")
    ax.set_xticks(x, [f"h = {h}" for h in ref.horizons])
    ax.set_ylabel("test RMSE / random-walk RMSE")
    ax.set_title("Main-model variants, test 2026 (dot: seed mean, bar: seed range; below 1 = beats RW)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out(cfg, "rmse_vs_rw.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    variants = [REFERENCE] + [v for v in args.variants if v != REFERENCE]

    cfg = load_config()
    device = get_device()
    datas = {v: prepare(variant_cfg(cfg, v)) for v in variants}
    check_same_origins(datas)
    ref = datas[REFERENCE]
    for s in ("train", "val", "test"):
        ix = ref.splits[s]
        print(f"{s:<5} {len(ix):>5} origins  {ref.dates[ix[0]].date()} .. {ref.dates[ix[-1]].date()}")
    if not args.eval_only:
        for seed in args.seeds:
            for v in variants:
                run(cfg, v, seed, datas[v], device, args.force)

    metrics, tests = evaluate(cfg, datas, variants, args.seeds)
    metrics.to_csv(out(cfg, "metrics.csv"), index=False)
    tests.to_csv(out(cfg, "tests.csv"), index=False)
    figure(cfg, datas, variants, args.seeds)
    params = {v: sum(p.numel() for p in build_model(datas[v], variant_cfg(cfg, v)).parameters()) for v in variants}
    mcols = ["split", "model", "horizon", "n", "rmse_usd", "mae_usd", "dir_acc", "R2_oos_vs_RW", "seed_rmse_std"]
    dcols = ["split", "horizon", "test", "DM", "p_value", "p_holm", "CW", "CW_p_value"]
    pcols = ["split", "horizon", "test", "hit_rate", "PT", "PT_p_value", "n"]
    dm, pt = tests[~tests.test.str.startswith("direction")], tests[tests.test.str.startswith("direction")]
    with open(out(cfg, "summary.md"), "w") as f:
        f.write(f"Seeds {args.seeds}; forecasts averaged over seeds. Parameters: "
                + ", ".join(f"{LABELS[v]} {n:,}" for v, n in params.items()) + ".\n"
                "Choose on validation (2025). The test year 2026 was already seen in earlier project work.\n\n")
        f.write(metrics[mcols].round(4).to_markdown(index=False) + "\n\n")
        f.write(dm[dcols].round(4).to_markdown(index=False) + "\n\n")
        f.write(pt[pcols].round(4).to_markdown(index=False) + "\n")
    pd.set_option("display.width", 250)
    print("\nparameters: " + ", ".join(f"{LABELS[v]} {n:,}" for v, n in params.items()))
    print(metrics[mcols].round(4).to_string(index=False))
    print(dm[dcols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
