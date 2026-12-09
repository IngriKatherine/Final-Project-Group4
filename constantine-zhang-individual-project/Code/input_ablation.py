"""
Satellite x chart comparison: what each input model adds to the main model.

Four versions of the main model, identical except for the two input models:

               no chart        chart
  no sat       base            chart
  satellite    sat             both      <- the main model with both input models

The satellite switch removes the Hormuz supply columns and the availability flag from the
short-memory branch (done here, after data preparation, so main_model/data.py is untouched).
The chart switch is model.chart.enabled. Everything else (architecture, training loop, origins,
split, target scaling) is whatever config.yaml says, so the same script runs unchanged on any
future main model.

Plan, fixed before running
  Primary tests (Holm correction over the five tests x three horizons, per split):
    sat   vs base    does the satellite help?               (no chart in either)
    chart vs base    does the chart help?                   (no satellite in either)
    both  vs base    do the two together help?
    both  vs chart   does the satellite add anything once the chart is in?
    both  vs sat     does the chart add anything once the satellite is in?
  Every pair is nested (the larger model has extra inputs), so each gets Diebold-Mariano and
  Clark-West. Every version is also compared with the random walk (secondary, not corrected).
  Choose on VALIDATION (2025). 2026 was already seen in earlier project work.

Caveat built into the data: the satellite series start in 2023, so the training years hold only
about two years of satellite data. A null result for the satellite is therefore weak evidence;
the script prints the coverage so the report can state it.

Outputs (Code/results/input_ablation/)
  runs/{variant}_s{seed}.json, predictions/{variant}_s{seed}.npz
  coverage.csv, metrics.csv, tests.csv, summary.md, rmse_vs_rw.png

Usage (from Code/):
    python -u -m main_model.input_ablation                 # all four, seeds 0 1 2
    python -u -m main_model.input_ablation --seeds 0 1     # faster
    python -m main_model.input_ablation --eval-only        # rebuild tables from saved forecasts
    python -u -m main_model.input_ablation --long-memory tdnn   # same comparison, TDNN long memory
                                                               # -> results/input_ablation_tdnn/
    python -u -m main_model.input_ablation --test-year 2025 --variants base sat
        extra rolling fold: train to 2023, validate 2024, test 2025 -> results/input_ablation_y2025/
        (earlier folds are pointless for the satellite: its data start in 2023)
    python -u -m main_model.input_ablation --train-end 2021
        multi-year validation: train to 2021, validate 2022-2025, test 2026 -> results/input_ablation_train2021/
        runs base and "+ AIS only" (the image series start in 2023, so they would have no training data);
        add --long-memory tdnn for the TDNN version
    python -u -m main_model.input_ablation --deep --interactions both
        deeper networks and interactions (definitions from arch_experiments.py) -> results/input_ablation_deep_iboth/
    --supply level | growth overrides data.inputs.supply for the satellite and AIS series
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
from main_model.data import AVAILABLE_FLAG, SUPPLY_COLUMNS, WindowDataset, prepare, price_metrics
from main_model.model import build_model, get_device, predict
from main_model.significance import clark_west, diebold_mariano, holm, pesaran_timmermann
from project import load_config, path, save_json

VARIANTS = {                      # variant -> (chart on, satellite: False | True | "ais")
    "base": (False, False),
    "sat": (False, True),
    "chart": (True, False),
    "both": (True, True),
    "ais": (False, "ais"),        # AIS ship-tracking flow only (starts 2019), no image series
}
DEFAULT_VARIANTS = ["base", "sat", "chart", "both"]
LABELS = {"base": "Base (neither)", "sat": "+ satellite", "chart": "+ chart", "both": "+ both",
          "ais": "+ AIS only", "rw": "Random walk"}
PAIRS = [                         # (larger, smaller, question)
    ("sat", "base", "satellite, no chart"),
    ("chart", "base", "chart, no satellite"),
    ("both", "base", "both together"),
    ("both", "chart", "satellite given chart"),
    ("both", "sat", "chart given satellite"),
    ("ais", "base", "AIS only, no chart"),
    ("sat", "ais", "image series given AIS"),
]
AIS_COL = "HZ_AIS_FLOW_MBD"
SAT_COLS = SUPPLY_COLUMNS + [AVAILABLE_FLAG]
FOLDER = "input_ablation"         # results/input_ablation_tdnn when --long-memory tdnn


def out(cfg: dict, *parts):
    f = path(cfg, "results_dir", FOLDER, *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def variant_cfg(cfg: dict, variant: str) -> dict:
    c = copy.deepcopy(cfg)
    c["model"].setdefault("chart", {})["enabled"] = VARIANTS[variant][0]
    return c


def _base_col(c: str) -> str:
    return c[:-len("_xWTI")] if c.endswith("_xWTI") else c     # interaction features (data.interactions)


def drop_satellite(d, keep_cols=()):
    """Remove the satellite columns and their x WTI interactions (except keep_cols) from the short-memory
    inputs. Same origins, same scaling."""
    d = copy.copy(d)
    keep = [i for i, c in enumerate(d.short_cols) if _base_col(c) not in SAT_COLS or _base_col(c) in keep_cols]
    d.x_short = np.ascontiguousarray(d.x_short[:, keep])
    d.short_cols = [d.short_cols[i] for i in keep]
    d.stats = dict(d.stats)
    n_scaled = len(d.stats["short_mean"])                      # interaction columns carry no scaling stats
    for k in ("short_mean", "short_std"):
        d.stats[k] = [d.stats[k][i] for i in keep if i < n_scaled]
    return d


def variant_data(cfg: dict, variant: str, full):
    mode = VARIANTS[variant][1]
    if mode == "ais":
        return drop_satellite(full, keep_cols=(AIS_COL,))
    return full if mode else drop_satellite(full)


def coverage(d) -> pd.DataFrame:
    flag = d.short_cols.index(AVAILABLE_FLAG)
    stats = d.stats
    raw = np.asarray(d.x_short[:, flag]) * stats["short_std"][flag] + stats["short_mean"][flag]
    rows = []
    for s in ("train", "val", "test"):
        ix = d.splits[s]
        has = raw[ix] > 0.5
        first = d.dates[ix][has][0].date() if has.any() else None
        rows.append({"split": s, "origins": len(ix), "with_satellite": int(has.sum()),
                     "share": round(float(has.mean()), 3), "first_satellite_day": first})
    return pd.DataFrame(rows)


def run(cfg: dict, variant: str, seed: int, d, device, force: bool) -> None:
    stem = f"{variant}_s{seed}"
    jf, pf = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.npz")
    if jf.exists() and pf.exists() and not force:
        print(f"[skip] {stem} already done")
        return
    vcfg = variant_cfg(cfg, variant)
    t0 = time.time()
    print(f"{stem}: training, short inputs {d.short_cols}, chart {'on' if VARIANTS[variant][0] else 'off'}",
          flush=True)
    model, history, best_epoch = fit(vcfg, d, seed, device, stem)
    preds = {s: predict(model, DataLoader(WindowDataset(d, s, vcfg), batch_size=256), device) for s in ("val", "test")}
    np.savez(pf, **preds)
    m_val, m_test = (price_metrics(d, s, preds[s]) for s in ("val", "test"))
    save_json({"run": stem, "variant": variant, "chart": VARIANTS[variant][0], "satellite": VARIANTS[variant][1],
               "seed": seed, "best_epoch": best_epoch, "n_params": sum(p.numel() for p in model.parameters()),
               "train_seconds": time.time() - t0, "short_cols": d.short_cols,
               "val": m_val.to_dict("records"), "test": m_test.to_dict("records"), "history": history}, jf)
    print(f"{stem}: best epoch {best_epoch}, val RMSE {m_val.rmse_usd.mean():.3f}, test RMSE "
          + ", ".join(f"h{h} {r:.3f}" for h, r in zip(m_test.horizon, m_test.rmse_usd)) + f"  ({time.time() - t0:.0f}s)",
          flush=True)


def evaluate(cfg: dict, datas: dict, seeds: list[int]):
    vs = list(datas)
    ref = datas[vs[0]]                                  # all versions share origins, targets and prices
    if ref.target_transform != "growth":
        raise SystemExit("input_ablation compares against the random walk in growth terms: use target_transform: growth")
    n_h = len(ref.horizons)
    rw_scaled = ((0.0 - np.asarray(ref.stats["y_mean"])) / np.asarray(ref.stats["y_std"])).astype(np.float32)
    rows, tests = [], []
    for split in ("val", "test"):
        idx = ref.splits[split]
        rw = np.tile(rw_scaled, (len(idx), 1))
        rw_rmse = price_metrics(ref, split, rw).set_index("horizon").rmse_usd
        price = {"rw": np.repeat(ref.price[idx, None], n_h, axis=1)}
        for v in vs + ["rw"]:
            if v == "rw":
                per_seed, ys = [], rw
            else:
                per_seed = [np.load(out(cfg, "predictions", f"{v}_s{s}.npz"))[split] for s in seeds]
                ys = np.mean(per_seed, axis=0)
            d = datas.get(v, ref)
            m = price_metrics(d, split, ys)
            sd = (pd.DataFrame([price_metrics(d, split, p).rmse_usd.values for p in per_seed]).std().values
                  if per_seed else np.full(n_h, np.nan))
            for r, s in zip(m.to_dict("records"), sd):
                rows.append({"split": split, "model": LABELS[v], **r, "dir_acc": np.nan if v == "rw" else r["dir_acc"],
                             "R2_oos_vs_RW": 1 - r["rmse_usd"] ** 2 / rw_rmse[r["horizon"]] ** 2, "seed_rmse_std": s})
            if v != "rw":
                price[v] = d.price[idx, None] * np.exp(d.returns(ys))

        for j, h in enumerate(ref.horizons):
            ok = ~np.isnan(ref.y[idx, j])
            y, b = ref.true_price[idx, j][ok], ref.price[idx][ok]
            f = {k: p[ok, j] for k, p in price.items()}
            for big, small, q in [p for p in PAIRS if p[0] in datas and p[1] in datas]:
                tests.append({"split": split, "horizon": h, "test": f"{LABELS[big]} vs {LABELS[small]} ({q})",
                              "primary": True, **diebold_mariano(y, f[big], f[small], h),
                              **clark_west(y, f[small], f[big], h)})
            for v in vs:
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
        tests.loc[k, "p_holm"] = holm(tests.loc[k, "p_value"].values)
        tests.loc[k, "CW_p_holm"] = holm(tests.loc[k, "CW_p_value"].values)
    return metrics, tests


def figure(cfg: dict, datas: dict, seeds: list[int]):
    vs = list(datas)
    ref = datas[vs[0]]
    idx = ref.splits["test"]
    rw_scaled = ((0.0 - np.asarray(ref.stats["y_mean"])) / np.asarray(ref.stats["y_std"])).astype(np.float32)
    rw = price_metrics(ref, "test", np.tile(rw_scaled, (len(idx), 1))).rmse_usd.values
    colors = {"base": "#888780", "sat": "#4a6fa5", "chart": "#d08c3a", "both": "#1D9E75", "ais": "#7F77DD"}
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(ref.horizons))
    width = 0.8 / len(vs)
    for k, v in enumerate(vs):
        ratios = np.array([price_metrics(datas[v], "test", np.load(out(cfg, "predictions", f"{v}_s{s}.npz"))["test"])
                           .rmse_usd.values / rw for s in seeds])
        xs, mean = x + (k - (len(vs) - 1) / 2) * width, ratios.mean(axis=0)
        ax.errorbar(xs, mean, yerr=[mean - ratios.min(axis=0), ratios.max(axis=0) - mean], fmt="o", ms=6,
                    color=colors[v], capsize=3, label=LABELS[v])
    ax.axhline(1.0, color="black", lw=0.8, ls="--")
    ax.set_xticks(x, [f"h = {h}" for h in ref.horizons])
    ax.set_ylabel("test RMSE / random-walk RMSE")
    ax.set_title(f"Satellite x chart, test {ref.dates[idx[0]].year} (dot: seed mean, bar: seed range; below 1 = beats RW)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out(cfg, "rmse_vs_rw.png"), dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=None, choices=list(VARIANTS),
                    help="versions to train and compare (default: base sat chart both; with --train-end before 2023: base ais)")
    ap.add_argument("--test-year", type=int, default=None,
                    help="one rolling fold: train to year-2, validate year-1, test year only")
    ap.add_argument("--train-end", type=int, default=None,
                    help="multi-year validation: train to this year, validate from the next year to 2025, test 2026")
    ap.add_argument("--long-memory", choices=["lstm", "tdnn"], default=None,
                    help="override model.long_memory.type; tdnn writes to results/input_ablation_tdnn/")
    ap.add_argument("--deep", action="store_true",
                    help="deeper networks, as in arch_experiments.py: long LSTM 3 layers / TDNN 11 conv layers, "
                         "short LSTM 2 layers, fusion 2 hidden layers")
    ap.add_argument("--interactions", choices=["feat", "layer", "both"], default=None,
                    help="feat: every input x WTI's own input as extra inputs; layer: long x short branch "
                         "product in the fusion; both")
    ap.add_argument("--supply", choices=["growth", "level"], default=None,
                    help="override data.inputs.supply (the satellite and AIS series)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args(argv)

    global FOLDER
    FOLDER = "input_ablation"                   # reset: main() may be called several times (run_comparisons.py)
    cfg = load_config()
    if args.long_memory:
        cfg["model"]["long_memory"]["type"] = args.long_memory
    long_type = cfg["model"]["long_memory"].get("type", "lstm")
    if long_type != "lstm":
        FOLDER = f"input_ablation_{long_type}"
    if args.deep or args.interactions:
        from main_model.arch_experiments import DEEP, FEAT, LAYER
        extra = {**(DEEP if args.deep else {}),
                 **(FEAT if args.interactions in ("feat", "both") else {}),
                 **(LAYER if args.interactions in ("layer", "both") else {})}
        for dotted, value in extra.items():
            node = cfg
            *keys, last = dotted.split(".")
            for k in keys:
                node = node.setdefault(k, {})
            node[last] = value
        FOLDER += ("_deep" if args.deep else "") + (f"_i{args.interactions}" if args.interactions else "")
    if args.supply:
        cfg["data"].setdefault("inputs", {})["supply"] = args.supply
        FOLDER += f"_supply{args.supply}"
    if args.test_year and args.train_end:
        raise SystemExit("use --test-year or --train-end, not both")
    if args.variants is None:
        args.variants = ["base", "ais"] if args.train_end and args.train_end < 2023 else DEFAULT_VARIANTS
    if args.train_end:
        y = args.train_end
        no_images = [v for v in args.variants if VARIANTS[v][1] is True]
        if y < 2023 and no_images:
            raise SystemExit(f"{no_images}: the satellite image series start in 2023, so with training ending in {y} "
                             "they would have no training data. Use --variants base ais (and chart if wanted).")
        if y < 2019 and "ais" in args.variants:
            raise SystemExit(f"AIS starts in 2019, so with training ending in {y} it has no training data.")
        cfg["split"]["train_end"] = f"{y}-12-31"
        FOLDER += f"_train{y}"
    if args.test_year:
        y = args.test_year
        cfg["split"]["train_end"], cfg["split"]["val_end"] = f"{y - 2}-12-31", f"{y - 1}-12-31"
        FOLDER += f"_y{y}"
    print(f"long memory: {long_type}  ->  results/{FOLDER}/")
    device = get_device()
    full = prepare(cfg)                         # one preparation: identical origins for every version
    if args.test_year:
        t = full.splits["test"]
        full.splits["test"] = t[full.dates[t].year == args.test_year]
    variants = [v for v in VARIANTS if v in args.variants]
    datas = {v: variant_data(cfg, v, full) for v in variants}
    for s in ("train", "val", "test"):
        ix = full.splits[s]
        print(f"{s:<5} {len(ix):>5} origins  {full.dates[ix[0]].date()} .. {full.dates[ix[-1]].date()}")
    cov = coverage(full)
    cov.to_csv(out(cfg, "coverage.csv"), index=False)
    print("\nsatellite coverage\n" + cov.to_string(index=False) + "\n")

    if not args.eval_only:
        for seed in args.seeds:
            for v in variants:
                run(cfg, v, seed, datas[v], device, args.force)

    missing = [f"{v}_s{s}" for v in variants for s in args.seeds if not out(cfg, "predictions", f"{v}_s{s}.npz").exists()]
    if missing:
        raise SystemExit(f"not all runs are done yet, missing: {missing}")
    metrics, tests = evaluate(cfg, datas, args.seeds)
    metrics.to_csv(out(cfg, "metrics.csv"), index=False)
    tests.to_csv(out(cfg, "tests.csv"), index=False)
    figure(cfg, datas, args.seeds)
    params = {v: sum(p.numel() for p in build_model(datas[v], variant_cfg(cfg, v)).parameters()) for v in variants}
    n_pairs = sum(1 for p in PAIRS if p[0] in datas and p[1] in datas)
    v0, v1 = int(cfg['split']['train_end'][:4]) + 1, int(cfg['split']['val_end'][:4])
    split_line = (f"Split: train to {v0 - 1}, validate {v0 if v0 == v1 else f'{v0} to {v1}'}, "
                  f"test {full.dates[full.splits['test'][0]].year}.\n")

    mcols = ["split", "model", "horizon", "n", "rmse_usd", "mae_usd", "dir_acc", "R2_oos_vs_RW", "seed_rmse_std"]
    dcols = ["split", "horizon", "test", "DM", "p_value", "p_holm", "CW", "CW_p_value", "CW_p_holm"]
    pcols = ["split", "horizon", "test", "hit_rate", "PT", "PT_p_value", "n"]
    prim = tests[tests.primary]
    rw_t = tests[~tests.primary & ~tests.test.str.startswith("direction")]
    pt = tests[tests.test.str.startswith("direction")]
    with open(out(cfg, "summary.md"), "w") as f:
        settings = (f"long memory: {long_type}" + (", deeper" if args.deep else "")
                    + (f", interactions: {args.interactions}" if args.interactions else "")
                    + f", supply inputs: {cfg['data'].get('inputs', {}).get('supply', 'level')}")
        f.write(f"# Satellite x chart comparison ({settings})\n\n"
                f"Seeds {args.seeds}; forecasts averaged over seeds. Parameters: "
                + ", ".join(f"{LABELS[v]} {n:,}" for v, n in params.items()) + ".\n"
                + split_line +
                "Plan and tests fixed in main_model/input_ablation.py before running. Choose on validation; "
                "2026 was already seen in earlier project work.\n\n"
                "## Satellite coverage\n\n" + cov.to_markdown(index=False) + "\n\n"
                "## Accuracy\n\n" + metrics[mcols].round(4).to_markdown(index=False) + "\n\n"
                f"## Primary tests (Holm over {n_pairs} pairs x 3 horizons, per split)\n\n"
                + prim.reindex(columns=dcols).round(4).to_markdown(index=False) + "\n\n"
                "## Each version vs the random walk\n\n"
                + rw_t.reindex(columns=dcols).drop(columns=["p_holm", "CW_p_holm"]).round(4).to_markdown(index=False)
                + "\n\n## Direction (Pesaran-Timmermann, non-overlapping origins)\n\n"
                + pt[pcols].round(4).to_markdown(index=False) + "\n")
    pd.set_option("display.width", 250)
    print(metrics[mcols].round(4).to_string(index=False))
    print(prim.reindex(columns=dcols).round(4).to_string(index=False))
    print(f"\n-> {out(cfg, 'summary.md')}")
    return out(cfg, "summary.md").parent


if __name__ == "__main__":
    main()
