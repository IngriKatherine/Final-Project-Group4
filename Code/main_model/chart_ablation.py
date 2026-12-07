"""
Does the chart branch help the main model?

For each seed, train the main model twice on identical data, split, scaling, loss and early
stopping (the loop of main_model/train.py):

    with_chart   as configured
    no_chart     model.chart.enabled = false: no CNN encoder, no chart neurons in the fusion layer

Both are scored on validation (2025) and test (2026) in USD per barrel, with forecasts averaged over
seeds. The with_chart model is also scored with every chart replaced by the average training chart
("blank charts"), which shows how much the trained network relies on the chart at all.

Background (README_image_cnn.md): on its own the chart CNN had no forecasting skill on WTI, and its
output used as an LSTM input did not improve forecasts. This repeats the question in the main model,
where the chart branch holds most of the parameters.

Outputs (Code/results/chart_ablation/)
  runs/{variant}_s{seed}.json         best epoch, parameters, validation and test metrics, history
  predictions/{variant}_s{seed}.npz   standardised forecasts (val, test; *_blank for with_chart)
  models/{variant}_s{seed}.pt         weights + config + scaling statistics
  metrics.csv, tests.csv, summary.md, rmse_vs_rw.png

Usage (from Code/):
    python -m main_model.chart_ablation                     # seeds 0 1 2
    python -m main_model.chart_ablation --seeds 0 1 2 3 4
    python -m main_model.chart_ablation --eval-only         # rebuild tables from saved forecasts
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
from torch.utils.data import DataLoader, Dataset

from main_model.data import WindowDataset, prepare, price_metrics
from main_model.model import build_model, gamma_cfg, get_device, predict
from main_model.significance import clark_west, diebold_mariano, holm, pesaran_timmermann
from main_model.train import HIGHER_IS_BETTER, make_optimizer, masked_loss
from project import load_config, path, save_json, set_seed

VARIANTS = ("with_chart", "no_chart")
LABELS = {"with_chart": "Main model, with chart", "no_chart": "Main model, no chart",
          "blank": "With chart, blank charts", "rw": "Random walk"}


def out(cfg: dict, *parts):
    f = path(cfg, "results_dir", "chart_ablation", *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def base_cfg(cfg: dict) -> dict:
    """The setup the saved results were produced with: LSTM long memory, supply levels, no input cap, no GPR."""
    c = copy.deepcopy(cfg)
    c["model"]["long_memory"]["type"] = "lstm"
    c["data"]["inputs"]["supply"] = "level"
    c["data"]["input_clip"] = None
    c["data"]["gpr"]["enabled"] = False
    c["data"]["trends"]["enabled"] = False
    return c


def variant_cfg(cfg: dict, variant: str) -> dict:
    c = base_cfg(cfg)
    c["model"]["chart"]["enabled"] = variant == "with_chart"
    return c


class BlankCharts(Dataset):
    """Same windows, but every chart replaced by one fixed image."""

    def __init__(self, base: WindowDataset, blank: torch.Tensor):
        self.base, self.blank = base, blank

    def __len__(self):
        return len(self.base)

    def __getitem__(self, k):
        xl, xs, _, y = self.base[k]
        return xl, xs, self.blank, y


# -----------------------------------------------------------------------------
def fit(cfg: dict, data, seed: int, device, label: str = ""):
    """Exactly the training loop of main_model/train.py, with the best weights kept in memory."""
    t = cfg["training"]
    set_seed(seed)
    model = build_model(data, cfg).to(device)
    opt = make_optimizer(model, t, gamma_cfg(cfg)["mu_lr_mult"])
    train_dl = DataLoader(WindowDataset(data, "train", cfg), batch_size=t["batch_size"], shuffle=True,
                          num_workers=t["num_workers"], generator=torch.Generator().manual_seed(seed))
    val_dl = DataLoader(WindowDataset(data, "val", cfg), batch_size=256, shuffle=False)
    y_val = torch.from_numpy(data.y[data.splits["val"]])
    index = t["performance_index"]
    sign = -1 if index in HIGHER_IS_BETTER else 1
    best, best_epoch, best_state, history = np.inf, 0, None, []
    for epoch in range(1, t["max_epochs"] + 1):
        t0 = time.time()
        model.train()
        losses = []
        for xl, xs, im, y in train_dl:
            xl, xs, im, y = xl.to(device), xs.to(device), im.to(device), y.to(device)
            opt.zero_grad()
            loss = masked_loss(model(xl, xs, im), y, t["loss"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            losses.append(loss.item())
        vp = predict(model, val_dl, device)
        score = float(price_metrics(data, "val", vp)[index].mean())
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_loss": masked_loss(torch.from_numpy(vp), y_val, t["loss"]).item(), f"val_{index}": score})
        improved = sign * score < best
        if improved:
            best, best_epoch, best_state = sign * score, epoch, copy.deepcopy(model.state_dict())
        print(f"   {label} epoch {epoch:>3}  train {history[-1]['train_loss']:.4f}  val {index} {score:.4f}"
              f"{'  *' if improved else ''}  ({time.time() - t0:.0f}s)", flush=True)
        if epoch - best_epoch >= t["patience"]:
            break
    model.load_state_dict(best_state)
    return model, history, best_epoch


def run(cfg: dict, data, variant: str, seed: int, device, blank: torch.Tensor, force: bool) -> None:
    stem = f"{variant}_s{seed}"
    jf, pf = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.npz")
    if jf.exists() and pf.exists() and not force:
        print(f"[skip] {stem} already done")
        return
    vcfg = variant_cfg(cfg, variant)
    t0 = time.time()
    print(f"{stem}: training ...", flush=True)
    model, history, best_epoch = fit(vcfg, data, seed, device, stem)
    preds = {}
    for split in ("val", "test"):
        ds = WindowDataset(data, split, vcfg)
        preds[split] = predict(model, DataLoader(ds, batch_size=256), device)
        if variant == "with_chart":
            preds[f"{split}_blank"] = predict(model, DataLoader(BlankCharts(ds, blank), batch_size=256), device)
    np.savez(pf, **preds)
    torch.save({"state_dict": model.state_dict(), "config": vcfg, "stats": data.stats, "epoch": best_epoch},
               out(cfg, "models", f"{stem}.pt"))
    m_val, m_test = (price_metrics(data, s, preds[s]) for s in ("val", "test"))
    n_params = sum(p.numel() for p in model.parameters())
    save_json({"run": stem, "variant": variant, "seed": seed, "best_epoch": best_epoch, "n_params": n_params,
               "train_seconds": time.time() - t0, "val": m_val.to_dict("records"), "test": m_test.to_dict("records"),
               "history": history}, jf)
    print(f"{stem}: {n_params:,} parameters, best epoch {best_epoch}, "
          f"val RMSE {m_val.rmse_usd.mean():.3f}, test RMSE " +
          ", ".join(f"h{h} {r:.3f}" for h, r in zip(m_test.horizon, m_test.rmse_usd)) +
          f"  ({time.time() - t0:.0f}s)", flush=True)


# -----------------------------------------------------------------------------
def evaluate(cfg: dict, data, seeds: list[int]):
    P = {v: [np.load(out(cfg, "predictions", f"{v}_s{s}.npz")) for s in seeds] for v in VARIANTS}
    n_h = len(data.horizons)
    rw_scaled = ((0.0 - np.asarray(data.stats["y_mean"])) / np.asarray(data.stats["y_std"])).astype(np.float32)
    rows, tests = [], []
    for split in ("val", "test"):
        idx = data.splits[split]
        per_seed = {"with_chart": [p[split] for p in P["with_chart"]], "no_chart": [p[split] for p in P["no_chart"]],
                    "blank": [p[f"{split}_blank"] for p in P["with_chart"]]}
        fc = {k: np.mean(v, axis=0) for k, v in per_seed.items()}
        fc["rw"] = np.tile(rw_scaled, (len(idx), 1))
        rw_rmse = price_metrics(data, split, fc["rw"]).set_index("horizon").rmse_usd
        for key, ys in fc.items():
            m = price_metrics(data, split, ys)
            sd = (pd.DataFrame([price_metrics(data, split, s).rmse_usd.values for s in per_seed[key]]).std().values
                  if key in per_seed else np.full(n_h, np.nan))
            for r, s in zip(m.to_dict("records"), sd):
                rows.append({"split": split, "model": LABELS[key], **r,
                             "dir_acc": np.nan if key == "rw" else r["dir_acc"],
                             "R2_oos_vs_RW": 1 - r["rmse_usd"] ** 2 / rw_rmse[r["horizon"]] ** 2,
                             "seed_rmse_std": s})

        price = {k: data.price[idx, None] * np.exp(data.returns(v)) for k, v in fc.items()}
        for j, h in enumerate(data.horizons):
            ok = ~np.isnan(data.y[idx, j])
            y, b = data.true_price[idx, j][ok], data.price[idx][ok]
            f = {k: v[ok, j] for k, v in price.items()}

            def add(test, model, vs, nested):
                r = {"split": split, "horizon": h, "test": test, **diebold_mariano(y, f[model], f[vs], h)}
                if nested:
                    r.update(clark_west(y, f[vs], f[model], h))
                tests.append(r)

            add("with chart vs no chart", "with_chart", "no_chart", True)      # primary
            add("with chart vs blank charts", "with_chart", "blank", False)    # reliance on the chart
            add("with chart vs random walk", "with_chart", "rw", True)
            add("no chart vs random walk", "no_chart", "rw", True)
            step = np.arange(0, len(y), h)                                     # non-overlapping origins
            move = (y - b)[step]
            keep = move != 0                                                   # zero moves = holidays
            for k in ("with_chart", "no_chart"):
                pt = pesaran_timmermann(move[keep], (f[k] - b)[step][keep])
                tests.append({"split": split, "horizon": h, "test": f"direction (PT): {LABELS[k]}", **pt})

    metrics, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    prim = tests.test == "with chart vs no chart"
    tests["p_holm"] = np.nan
    for split in ("val", "test"):
        k = prim & (tests.split == split)
        tests.loc[k, "p_holm"] = holm(tests.loc[k, "p_value"].values)
    return metrics, tests


def figure(cfg: dict, data, seeds: list[int]):
    idx = data.splits["test"]
    rw_scaled = ((0.0 - np.asarray(data.stats["y_mean"])) / np.asarray(data.stats["y_std"])).astype(np.float32)
    rw = price_metrics(data, "test", np.tile(rw_scaled, (len(idx), 1))).rmse_usd.values
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.arange(len(data.horizons))
    for k, (v, c) in enumerate((("with_chart", "#4a6fa5"), ("no_chart", "#d08c3a"))):
        ratios = np.array([price_metrics(data, "test", np.load(out(cfg, "predictions", f"{v}_s{s}.npz"))["test"])
                           .rmse_usd.values / rw for s in seeds])
        xs, mean = x + (k - 0.5) * 0.25, ratios.mean(axis=0)
        ax.errorbar(xs, mean, yerr=[mean - ratios.min(axis=0), ratios.max(axis=0) - mean], fmt="o", ms=7,
                    color=c, capsize=4, label=LABELS[v])
        for r in ratios:
            ax.scatter(xs, r, color=c, s=10, alpha=0.5, zorder=3)
    ax.axhline(1.0, color="black", lw=0.8, ls="--")
    ax.text(x[-1] + 0.45, 1.0, "random walk", va="bottom", ha="right", fontsize=7)
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_xticks(x, [f"h = {h}" for h in data.horizons])
    ax.set_ylabel("test RMSE / random-walk RMSE")
    ax.set_title("Chart ablation, test 2026 (big dot: seed mean, bar: seed range; below 1 = beats RW)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out(cfg, "rmse_vs_rw.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--force", action="store_true", help="retrain even if a run exists")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    data = prepare(base_cfg(cfg))
    device = get_device()
    for s in ("train", "val", "test"):
        ix = data.splits[s]
        print(f"{s:<5} {len(ix):>5} origins  {data.dates[ix[0]].date()} .. {data.dates[ix[-1]].date()}")
    if not args.eval_only:
        tr = data.splits["train"]
        blank = torch.from_numpy(data.images[data.chart_idx[tr]].astype(np.float32).mean(axis=0))
        for seed in args.seeds:
            for variant in VARIANTS:
                run(cfg, data, variant, seed, device, blank, args.force)

    metrics, tests = evaluate(cfg, data, args.seeds)
    metrics.to_csv(out(cfg, "metrics.csv"), index=False)
    tests.to_csv(out(cfg, "tests.csv"), index=False)
    figure(cfg, data, args.seeds)
    params = {v: sum(p.numel() for p in build_model(data, variant_cfg(cfg, v)).parameters()) for v in VARIANTS}
    mcols = ["split", "model", "horizon", "n", "rmse_usd", "mae_usd", "dir_acc", "R2_oos_vs_RW", "seed_rmse_std"]
    dcols = ["split", "horizon", "test", "DM", "p_value", "p_holm", "CW", "CW_p_value"]
    pcols = ["split", "horizon", "test", "hit_rate", "PT", "PT_p_value", "n"]
    dm = tests[tests.test.str.startswith("with chart") | tests.test.str.startswith("no chart")]
    pt = tests[tests.test.str.startswith("direction")]
    with open(out(cfg, "summary.md"), "w") as f:
        f.write(f"Seeds {args.seeds}; forecasts averaged over seeds. Parameters: with chart {params['with_chart']:,}, "
                f"no chart {params['no_chart']:,} (chart branch {params['with_chart'] - params['no_chart']:,}).\n"
                "The test year 2026 was already seen in earlier project work, so it is not an untouched holdout.\n\n")
        f.write(metrics[mcols].round(4).to_markdown(index=False) + "\n\n")
        f.write(dm[dcols].round(4).to_markdown(index=False) + "\n\n")
        f.write(pt[pcols].round(4).to_markdown(index=False) + "\n")
    pd.set_option("display.width", 250)
    print(f"\nparameters: with chart {params['with_chart']:,}, no chart {params['no_chart']:,}")
    print(metrics[metrics.split == "test"][mcols].round(4).to_string(index=False))
    print(dm[dm.split == "test"][dcols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
