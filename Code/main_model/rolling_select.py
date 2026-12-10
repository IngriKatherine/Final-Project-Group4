"""
Model selection on rolling (walk-forward) windows; 2026 is kept as the final check only.

Why: choosing on the single 2025 validation year kept picking changes that hurt 2026. Here every
candidate is refitted for each test year Y = 2019 ... 2025: it trains on origins up to Y-2, chooses the
best epoch on Y-1 and forecasts every origin in Y. Those years include the 2020 crash and the 2022
spike, so a model has to hold up in more than one kind of market. The satellite supply inputs start in
2023, so in the rolling years they are switched off (set to their training mean) for every candidate;
in the final 2026 check (the usual split: train to 2024, validation 2025) they are on, as in the main
model.

Score  price RMSE in USD/bbl, averaged over the rolling years and the horizons (lower is better).
       Forecasts are averaged over the seeds first. 2026 is never used to rank or weight anything.

Candidate names: a base model, optionally followed by modifiers joined with "__":
  base       {setup}_{variant}_{arch} of main_model/arch_experiments.py, e.g. supply_level_feat_layer_tdnn
             (setups supply_level | growth | in_level; variants base feat layer feat_layer deep deep_all;
             arch lstm | tdnn)
  modifiers  adamw_wd{wd}_do{dropout}  AdamW with weight decay wd and dropout everywhere (plan step 3)
             gamma                     extra gamma-memory branch on the long inputs, 1000-day reach
             gammalong                 the long branch itself is a gamma memory (250 days)
             fgate1, fgate2            LSTM forget-gate bias 1 / 2 at initialisation (gates start open)
             fb_err                    past forecast errors (two stages) as extra long-memory inputs
             fb_err_gamma              past errors through their own gamma memory
             fb_both_gamma             past forecasts and errors through their own gamma memory
             kalman                    K3v futures-curve states as extra long-memory inputs (data.kalman;
                                       refitted per year on 2000 .. Y-2, input_models/curve/kim_rolling.py)
  e.g. supply_level_feat_layer_tdnn__adamw_wd0.0001_do0.4__gamma

Groups (--group)
  arch      every base model (3 setups x 6 variants x 2 archs = 36)
  wd        weight-decay grid with AdamW: wd 1e-6 1e-5 1e-4 1e-3 1e-2 x dropout 0.2 0.4, on --base models
  gamma     gamma and gammalong on --base models
  fgate     fgate1 and fgate2 on --base models (every model has the short-memory LSTM)
  feedback  fb_err, fb_err_gamma, fb_both_gamma on --base models
  kalman    kalman on --base models (needs the kim_rolling fits for every Y-2 first)
  --base defaults to the 3 best base models of the current ranking (run --group arch first).

Final check and ensembles (--final): the top --top (5) candidates of the rolling ranking are trained
once more on the usual split and forecast 2026. Two combinations of them (forecast log returns):
  equal-weight   simple average
  inverse-RMSE   weight of a model ~ 1 / its mean RMSE over the rolling years, per horizon. In the
                 rolling table year Y only uses the years before Y (2019: equal weights); for 2026 all
                 rolling years. The top 5 themselves are picked on all rolling years, so the ensemble
                 rows of the rolling years are optimistic; 2026 is the clean check.

Outputs (Code/results/rolling_select/)
  runs/{name}_y{year}_s{seed}.json, predictions/{name}_y{year}_s{seed}.npz, stage1/... (feedback)
  by_year.csv, ranking.csv, ensemble.csv, ensemble_weights.csv, summary.md

Usage (from Code/):
    python -u -m main_model.rolling_select --group arch                  # 36 bases x 7 years x 3 seeds
    python -u -m main_model.rolling_select --group wd                    # on the 3 best bases
    python -u -m main_model.rolling_select --group gamma feedback --base supply_level_feat_layer_tdnn
    python -u -m main_model.rolling_select --candidates growth_deep_tdnn__adamw_wd0.001_do0.4
    python -u -m main_model.rolling_select --final                       # 2026 for the top 5 + ensembles
    python -u -m main_model.rolling_select --eval-only
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from main_model.arch_experiments import ARCHS, SETUP_NAMES, VARIANTS
from main_model.data import AVAILABLE_FLAG, SUPPLY_COLUMNS, WindowDataset, prepare
from main_model.feedback import add_feedback, stage1_predictions
from main_model.model import feedback_cfg, gamma_depths, get_device, predict
from main_model.transform_experiments import setup_cfg
from project import load_config, path, save_json

ROLLING_YEARS = list(range(2019, 2026))
FINAL_YEAR = 2026
SEP = "__"

BASES = {f"{s}_{v}_{a}": (s, v, a) for s in SETUP_NAMES for v in VARIANTS for a in ARCHS}
WD_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
DROPOUTS = [0.2, 0.4]


def _dropout(p: float) -> dict:
    return {"model.long_memory.dropout": p, "model.short_memory.dropout": p, "model.fusion.dropout": p}


MODS = {f"adamw_wd{wd:g}_do{p:g}": {"training.optimizer": "adamw", "training.weight_decay": wd, **_dropout(p)}
        for wd in WD_GRID for p in DROPOUTS}
MODS.update({
    "gamma": {"model.gamma.enabled": True},
    "gammalong": {"model.long_memory.type": "gamma"},
    "fgate1": {"model.lstm_forget_bias": 1.0},
    "fgate2": {"model.lstm_forget_bias": 2.0},
    "fb_err": {"model.feedback.enabled": True, "model.feedback.kind": "error", "model.feedback.memory": "long"},
    "fb_err_gamma": {"model.feedback.enabled": True, "model.feedback.kind": "error", "model.feedback.memory": "gamma"},
    "fb_both_gamma": {"model.feedback.enabled": True, "model.feedback.kind": "both", "model.feedback.memory": "gamma"},
    "kalman": {"data.kalman.enabled": True},
})
FEEDBACK_MODS = {"fb_err", "fb_err_gamma", "fb_both_gamma"}
GROUP_MODS = {"wd": [m for m in MODS if m.startswith("adamw_")], "gamma": ["gamma", "gammalong"],
              "fgate": ["fgate1", "fgate2"],
              "feedback": sorted(FEEDBACK_MODS), "kalman": ["kalman"]}


def out(cfg: dict, *parts):
    f = path(cfg, "results_dir", "rolling_select", *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def _set(c: dict, dotted: str, value) -> None:
    node = c
    *keys, last = dotted.split(".")
    for k in keys:
        node = node.setdefault(k, {})
    node[last] = value


def parse(name: str) -> tuple[str, list[str]]:
    base, *mods = name.split(SEP)
    if base not in BASES:
        raise SystemExit(f"unknown base model {base!r}; choose from {sorted(BASES)}")
    for m in mods:
        if m not in MODS:
            raise SystemExit(f"unknown modifier {m!r} in {name!r}; choose from {sorted(MODS)}")
    return base, mods


def candidate_cfg(cfg: dict, name: str, year: int) -> dict:
    """Configuration of a candidate for test year `year` (train to year-2, validation year-1)."""
    from main_model.arch_experiments import run_cfg
    base, mods = parse(name)
    c = copy.deepcopy(run_cfg(cfg, *BASES[base]))
    for m in mods:
        for dotted, value in MODS[m].items():
            _set(c, dotted, value)
    c["split"]["train_end"] = f"{year - 2}-12-31"
    c["split"]["val_end"] = f"{year - 1}-12-31"
    return c


def stage1_name(name: str) -> str:
    base, mods = parse(name)
    return SEP.join([base] + [m for m in mods if m not in FEEDBACK_MODS])


_DATA_CACHE: dict = {}


def year_data(c: dict, year: int):
    """Prepared data for one refit: test = origins in `year`; satellite inputs off except in 2026."""
    satellite = year == FINAL_YEAR
    m = c["model"]
    key = json.dumps([c["data"], c["split"], m["horizons"], m["long_memory"]["lookback"],
                      m["short_memory"]["lookback"], m["short_memory"].get("ohlcv_features", False),
                      c["charts"], year, satellite], sort_keys=True, default=str)
    if key not in _DATA_CACHE:
        d = prepare(c)
        test = d.splits["test"]
        d.splits["test"] = test[d.dates[test].year == year]
        if not satellite:
            off = [d.short_cols.index(col) for col in SUPPLY_COLUMNS + [AVAILABLE_FLAG]
                   + [f"{s}_xWTI" for s in SUPPLY_COLUMNS] if col in d.short_cols]   # + interactions
            d.x_short[:, off] = 0.0
        if len(_DATA_CACHE) > 24:
            _DATA_CACHE.clear()
        _DATA_CACHE[key] = d
    return _DATA_CACHE[key]


def stage1(cfg: dict, name: str, year: int, seed: int, device, force: bool) -> np.ndarray:
    s1 = stage1_name(name)
    f = out(cfg, "stage1", f"{s1}_y{year}_s{seed}.npz")
    if f.exists() and not force:
        return np.load(f)["pred"]
    c1 = candidate_cfg(cfg, s1, year)
    folds = feedback_cfg(candidate_cfg(cfg, name, year))["folds"]
    pred = stage1_predictions(c1, year_data(c1, year), seed, device, folds, f"{s1}_y{year}_s{seed}")
    np.savez(f, pred=pred)
    return pred


def run(cfg: dict, name: str, year: int, seed: int, device, force: bool) -> None:
    from main_model.chart_ablation import fit
    stem = f"{name}_y{year}_s{seed}"
    jf, pf = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.npz")
    if jf.exists() and pf.exists() and not force:
        return
    c = candidate_cfg(cfg, name, year)
    d = year_data(c, year)
    t0 = time.time()
    if feedback_cfg(c)["enabled"]:
        d = add_feedback(d, stage1(cfg, name, year, seed, device, force), c)
    ix = d.splits["test"]
    print(f"{stem}: train {len(d.splits['train'])}  val {len(d.splits['val'])}  test {len(ix)} origins", flush=True)
    net, history, best_epoch = fit(c, d, seed, device, stem)
    pred = predict(net, DataLoader(WindowDataset(d, "test", c), batch_size=256), device)
    np.savez(pf, dates=d.dates[ix].values.astype("datetime64[D]").astype(np.int64), base=d.price[ix],
             true=d.true_price[ix], ok=~np.isnan(d.y[ix]), pred_ret=d.returns(pred), horizons=np.array(d.horizons))
    save_json({"run": stem, "candidate": name, "year": year, "seed": seed, "best_epoch": best_epoch,
               "n_params": sum(p.numel() for p in net.parameters()), "gamma_depth_days": gamma_depths(net),
               "train_seconds": time.time() - t0, "history": history}, jf)
    print(f"{stem}: best epoch {best_epoch}  ({time.time() - t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------------

def load(cfg: dict, name: str, year: int, seeds: list[int]) -> dict | None:
    files = [out(cfg, "predictions", f"{name}_y{year}_s{s}.npz") for s in seeds]
    if not all(f.exists() for f in files):
        return None
    z = [np.load(f) for f in files]
    for other in z[1:]:
        assert np.array_equal(other["dates"], z[0]["dates"]), f"{name} {year}: seeds have different origins"
    return {"dates": z[0]["dates"], "base": z[0]["base"], "true": z[0]["true"], "ok": z[0]["ok"],
            "horizons": [int(h) for h in z[0]["horizons"]], "ret": np.mean([x["pred_ret"] for x in z], axis=0)}


def rmse_rows(year: int, model: str, f: dict, ret: np.ndarray) -> list[dict]:
    rows = []
    for j, h in enumerate(f["horizons"]):
        ok = f["ok"][:, j]
        y, b = f["true"][ok, j], f["base"][ok]
        p = b * np.exp(ret[ok, j])
        rows.append({"year": year, "model": model, "horizon": h, "n": int(ok.sum()),
                     "rmse_usd": float(np.sqrt(np.mean((y - p) ** 2))),
                     "rmse_rw": float(np.sqrt(np.mean((y - b) ** 2)))})
    return rows


def known_candidates(cfg: dict) -> list[str]:
    d = out(cfg, "predictions", "x").parent
    names = {f.stem.rsplit("_y", 1)[0] for f in d.glob("*_y*_s*.npz")}
    return sorted(n for n in names if n.split(SEP)[0] in BASES)


def by_year_table(cfg: dict, names: list[str], years: list[int], seeds: list[int]) -> pd.DataFrame:
    rows = []
    for name in names:
        for year in years:
            f = load(cfg, name, year, seeds)
            if f is not None:
                rows += rmse_rows(year, name, f, f["ret"])
    return pd.DataFrame(rows, columns=["year", "model", "horizon", "n", "rmse_usd", "rmse_rw"])


def ranking(by_year: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Candidates with every rolling year, ranked by mean RMSE over years and horizons."""
    r = by_year[by_year.year.isin(years)]
    complete = r.groupby("model").year.nunique()
    r = r[r.model.isin(complete[complete == len(years)].index)]
    if r.empty:
        return pd.DataFrame()
    r = r.assign(ratio=r.rmse_usd / r.rmse_rw)
    rank = r.groupby("model").agg(score=("rmse_usd", "mean"), rw=("rmse_rw", "mean"), ratio=("ratio", "mean"))
    rank["vs_rw_pct"] = 100 * (rank.ratio - 1)
    for h, g in r.groupby("horizon"):
        rank[f"h={h}"] = g.groupby("model").rmse_usd.mean()
    per_year = r.groupby(["model", "year"]).agg(m=("rmse_usd", "mean"), rw=("rmse_rw", "mean"))
    rank["years_beat_rw"] = (per_year.m < per_year.rw).groupby("model").sum()
    for y in years:
        rank[str(y)] = per_year.m.xs(y, level="year")
    final = by_year[by_year.year == FINAL_YEAR]
    if not final.empty:
        rank[f"{FINAL_YEAR} (final check)"] = final.groupby("model").rmse_usd.mean()
    rank = rank.drop(columns=["ratio", "rw"]).sort_values("score")
    rank.insert(0, "rank", np.arange(1, len(rank) + 1))
    return rank


def ensembles(cfg: dict, members: list[str], years: list[int], seeds: list[int], by_year: pd.DataFrame):
    """Equal-weight and inverse-RMSE combinations of `members`, rolling years (walk-forward weights)
    and the final year (weights from every rolling year)."""
    rows, weights = [], []
    yr = by_year[by_year.model.isin(members)]
    for year in years + [FINAL_YEAR]:
        fs = {m: load(cfg, m, year, seeds) for m in members}
        if any(f is None for f in fs.values()):
            continue
        f0 = fs[members[0]]
        for m, f in fs.items():
            assert np.array_equal(f["dates"], f0["dates"]), f"{m} {year}: origins differ"
        rets = np.stack([fs[m]["ret"] for m in members])                       # (members, origins, n_h)
        prior = [y for y in years if y < year]
        w = np.full((len(members), len(f0["horizons"])), 1 / len(members))
        if prior:
            for j, h in enumerate(f0["horizons"]):
                past = yr[yr.year.isin(prior) & (yr.horizon == h)].groupby("model").rmse_usd.mean()
                inv = 1 / past.reindex(members).to_numpy()
                w[:, j] = inv / inv.sum()
        for i, m in enumerate(members):
            weights.append({"year": year, "model": m, **{f"w h={h}": w[i, j] for j, h in enumerate(f0["horizons"])}})
        rows += rmse_rows(year, "Equal-weight top", f0, rets.mean(axis=0))
        rows += rmse_rows(year, "Inverse-RMSE top", f0, np.einsum("mj,mtj->tj", w, rets))
        rows += rmse_rows(year, f"Best single ({members[0]})", f0, f0["ret"])
        rows += [{**r, "model": "Random walk", "rmse_usd": r["rmse_rw"]} for r in rmse_rows(year, "", f0, 0 * f0["ret"])]
    return pd.DataFrame(rows), pd.DataFrame(weights)


def summary(cfg: dict, rank: pd.DataFrame, ens: pd.DataFrame, weights: pd.DataFrame, years: list[int],
            seeds: list[int], top: int) -> str:
    lines = ["# Model selection on rolling windows: price RMSE (USD/bbl)", "",
             f"Rolling test years {years[0]}-{years[-1]} (train to Y-2, best epoch on Y-1, forecast Y; satellite "
             f"inputs off); seeds {seeds}, forecasts averaged over seeds. Score = mean RMSE over years and "
             f"horizons; vs_rw_pct = mean of RMSE / random-walk RMSE - 1. {FINAL_YEAR} (usual split, satellite on) "
             "is the final check and plays no part in the ranking. Lower is better.", ""]
    if not rank.empty:
        lines += [f"## Ranking ({len(rank)} candidates)", "", rank.round(3).to_markdown(), ""]
    if not ens.empty:
        e = ens.pivot_table(index=["model"], columns=["year"], values="rmse_usd", aggfunc="mean", sort=False)
        roll = [y for y in years if y in e.columns]
        e.insert(0, "rolling mean", e[roll].mean(axis=1))
        lines += [f"## Ensembles of the top {top} (mean RMSE over horizons)", "",
                  "Members: " + ", ".join(f"`{m}`" for m in rank.index[:top]), "",
                  "Inverse-RMSE weights of year Y use the years before Y only; the members were picked on all "
                  f"rolling years, so only {FINAL_YEAR} is a clean test.", "", e.round(3).to_markdown(), ""]
        h = ens[ens.year == FINAL_YEAR].pivot_table(index="model", columns="horizon", values="rmse_usd", sort=False)
        if not h.empty:
            h["mean"] = h.mean(axis=1)
            c_file = path(cfg, "results_dir", "experiments", "ensemble_metrics.csv")
            if c_file.exists():
                c = pd.read_csv(c_file)
                c = c[(c.split == "test") & (c.model == "LSTM + TDNN")].set_index("horizon").rmse_usd
                h.loc["Constantine's LSTM + TDNN (reference)"] = [*c.reindex(h.columns[:-1]).values, c.mean()]
            lines += [f"### {FINAL_YEAR} by horizon", "", h.round(3).to_markdown(), ""]
        wf = weights[weights.year == FINAL_YEAR]
        if not wf.empty:
            lines += [f"### Inverse-RMSE weights used for {FINAL_YEAR}", "",
                      wf.drop(columns="year").set_index("model").round(3).to_markdown(), ""]
    text = "\n".join(lines)
    out(cfg, "summary.md").write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", nargs="+", default=[], choices=["arch", *GROUP_MODS])
    ap.add_argument("--base", nargs="+", default=None, help="base models for the wd / gamma / feedback groups")
    ap.add_argument("--candidates", nargs="+", default=[])
    ap.add_argument("--years", nargs="+", type=int, default=ROLLING_YEARS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--final", action="store_true", help=f"train the top --top candidates for {FINAL_YEAR}")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if FINAL_YEAR in args.years:
        raise SystemExit(f"{FINAL_YEAR} is the final check: use --final, not --years")
    cfg = load_config()
    device = get_device()

    def current_ranking() -> pd.DataFrame:
        return ranking(by_year_table(cfg, known_candidates(cfg), args.years, args.seeds), args.years)

    todo = list(args.candidates)
    if "arch" in args.group:
        todo += list(BASES)
    mod_groups = [g for g in args.group if g in GROUP_MODS]
    if mod_groups:
        bases = args.base
        if bases is None:
            r = current_ranking()
            bases = [m for m in r.index if SEP not in m][:3]
            if not bases:
                raise SystemExit("no ranked base models yet: run --group arch first or pass --base")
            print("bases (best 3 of the current ranking):", ", ".join(bases))
        todo += [f"{b}{SEP}{m}" for b in bases for g in mod_groups for m in GROUP_MODS[g]]
    todo = list(dict.fromkeys(todo))
    for name in todo:
        parse(name)

    if not args.eval_only:
        t0, n = time.time(), 0
        for name in todo:
            for year in args.years:
                for seed in args.seeds:
                    run(cfg, name, year, seed, device, args.force)
                    n += 1
            print(f"== {name} done ({n} runs, {(time.time() - t0) / 60:.0f} min)", flush=True)
        if args.final:
            r = current_ranking()
            for name in r.index[:args.top]:
                for seed in args.seeds:
                    run(cfg, name, FINAL_YEAR, seed, device, args.force)

    names = known_candidates(cfg)
    by_year = by_year_table(cfg, names, args.years + [FINAL_YEAR], args.seeds)
    by_year.to_csv(out(cfg, "by_year.csv"), index=False)
    rank = ranking(by_year, args.years)
    if rank.empty:
        raise SystemExit("no candidate has every rolling year yet")
    rank.to_csv(out(cfg, "ranking.csv"))
    ens, weights = ensembles(cfg, list(rank.index[:args.top]), args.years, args.seeds, by_year)
    ens.to_csv(out(cfg, "ensemble.csv"), index=False)
    weights.to_csv(out(cfg, "ensemble_weights.csv"), index=False)
    pd.set_option("display.width", 250)
    print(summary(cfg, rank, ens, weights, args.years, args.seeds, args.top))


if __name__ == "__main__":
    main()
