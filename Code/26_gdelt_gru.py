"""
26_gdelt_gru.py  -  GDELT-enhanced GRU vs price-only GRU, ARIMA, Ridge, XGBoost and the random walk

Design (fixed before training; see README_gdelt.md and gdelt_config.yaml)
  * Proposed model: GRU on WTI returns + 4 GDELT news inputs (configs.price_news).
  * Benchmarks on the SAME samples, horizons (1, 5, 20 trading days) and metrics:
      random_walk, arima (03_baselines.py), gru_price_only, ridge_news, xgb_news (oilfc/gdelt_bench.py)
  * GRU and XGBoost: seeds 0, 1, 2, forecasts averaged over seeds. ARIMA and Ridge are deterministic.
  * Split by target date: train 2017-2021, val 2022, test 2023-2025 (primary),
    2026 to the end of the market data (secondary).

Tests (seed-averaged price forecasts)
  * Primary: gru_price_news vs gru_price_only, Diebold-Mariano (HLN, Bartlett), Holm over horizons
  * Every model vs the random walk: DM (two-sided) and Clark-West (one-sided), Holm over horizons
  * Every benchmark vs gru_price_news: DM, Holm over horizons (secondary)
  * Reliance: gru_price_news scored with its news inputs at the training mean
  * Pesaran-Timmermann directional test on non-overlapping origins

Every model writes its own prediction files, so models can run as parallel processes.

Outputs
  data/gdelt/processed/news_features.csv, data_audit.json
  results/gdelt/predictions/{model}_h{h}_s{seed}_{split}.csv
  results/gdelt/runs/{model}.csv                 training details per run
  results/gdelt/tables/metrics.csv, tests.csv, summary.md

Usage
  python 26_gdelt_gru.py --check                              # data audit only
  python 26_gdelt_gru.py --models arima                       # one or more models
  python 26_gdelt_gru.py --models gru_price_only
  python 26_gdelt_gru.py --models gru_price_news ridge_news xgb_news   # need GDELT tone + volume
  python 26_gdelt_gru.py --evaluate                           # tables from whatever predictions exist
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from oilfc.cra_metrics import holm, pesaran_timmermann
from oilfc.gdelt import NEWS_FEATURES, NewsDataMissing, build_gdelt_datasets, build_news_features, \
    feature_frame, flag_valid, load_daily, load_market
from oilfc.metrics import all_metrics, clark_west, diebold_mariano, oos_r2
from oilfc.utils import CODE_DIR, load_config, path, save_json, set_seed

PERIODS = {"test": "2023-2025 (primary)", "holdout": "2026 (secondary)"}
SPLITS = ("val", "test", "holdout")
CONFIG_OF = {"gru_price_only": "price_only", "gru_price_news": "price_news",
             "ridge_news": "price_news", "xgb_news": "price_news", "arima": "price_only"}
NEEDS_NEWS = {"gru_price_news", "ridge_news", "xgb_news"}
ALL_MODELS = ["arima", "gru_price_only", "gru_price_news", "ridge_news", "xgb_news"]
PROPOSED, PRICE_GRU = "gru_price_news", "gru_price_only"


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def audit(cfg, lv) -> pd.DataFrame:
    daily = load_daily(cfg)
    d = flag_valid(daily, cfg)
    news = build_news_features(cfg, lv.index, daily)
    news.to_csv(path(cfg, "processed_dir", "news_features.csv"))
    rep = {"gdelt_first_day": str(daily.index.min().date()), "gdelt_last_day": str(daily.index.max().date()),
           "market_first_day": str(lv.index.min().date()), "market_last_day": str(lv.index.max().date())}
    bounds = {"train 2017-2021": ("2017-01-03", "2021-12-31"), "val 2022": ("2022-01-01", "2022-12-31"),
              "test 2023-2025": ("2023-01-01", "2025-12-31"), "2026": ("2026-01-01", "2026-12-31")}
    rep["by_period"] = {}
    for name, (a, b) in bounds.items():
        dd, nn = d.loc[a:b], news.loc[a:b]
        rep["by_period"][name] = {
            "calendar_days": len(dd),
            "gdelt_days_absent": int(dd["articles"].isna().sum()),
            "gdelt_days_degraded": int((dd["articles"].notna() & ~dd["valid"]).sum()),
            "tone_absent_on_valid_days": int((dd["valid"] & dd["tone"].isna()).sum()),
            "trading_rows": len(nn),
            "rows_without_valid_news": int((~nn["news_valid"]).sum()),
            "rows_imputed_to_mean": int(nn["news_share"].isna().sum()),
            "mean_articles_per_day": float(dd["articles"].mean()),
            "mean_total_monitored": float(dd["total"].mean()),
            "mean_tone": float(dd["tone"].mean()),
        }
    r_next = np.log(lv["WTI"]).diff().shift(-1)
    tr = news.loc["2017-01-03":"2021-12-31"]
    rep["train_corr_with_next_day_return"] = {c: float(tr[c].corr(r_next.loc[tr.index])) for c in NEWS_FEATURES}
    save_json(rep, path(cfg, "processed_dir", "data_audit.json"))
    print(json.dumps(rep, indent=2))
    return news


def news_or_placeholder(cfg, lv, need: bool) -> pd.DataFrame:
    """Real news features, or all-NaN columns for price-only models (samples do not depend on them)."""
    try:
        return build_news_features(cfg, lv.index)
    except NewsDataMissing:
        if need:
            raise
        return pd.DataFrame(np.nan, index=lv.index, columns=NEWS_FEATURES)


def subdir(cfg, key: str, name: str):
    """results/gdelt/<name>/ (created if needed; oilfc.utils.path only creates the top folder)."""
    d = path(cfg, key) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_pred(cfg, model: str, h: int, seed: int, split: str, sp, r_hat: np.ndarray) -> None:
    pd.DataFrame({"origin_date": sp.origin_dates, "target_date": sp.target_dates,
                  "base_price": sp.base_price, "true_price": sp.true_price,
                  "pred_return": r_hat, "pred_price": sp.base_price * np.exp(r_hat)}
                 ).to_csv(subdir(cfg, "results_dir", "predictions") / f"{model}_h{h}_s{seed}_{split}.csv", index=False)


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
def run_gru(cfg, model_name, prep, h, runs) -> None:
    import torch

    from oilfc.data import torch_loader
    from oilfc.models import build_model, count_parameters
    from oilfc.train import predict, train_model

    torch.set_num_threads(cfg.get("torch_threads", 2))
    device = torch.device("cpu")
    for seed in cfg["seeds"]:
        set_seed(seed)
        model = build_model(cfg, len(prep.features))
        tr = torch_loader(prep.splits["train"], cfg["training"]["batch_size"], shuffle=True)
        va = torch_loader(prep.splits["val"], cfg["training"]["batch_size"], shuffle=False)
        model, hist = train_model(model, tr, va, cfg, device, verbose=False)
        print(f"  {model_name} h={h} seed {seed}: {hist['epochs_run']} epochs, "
              f"best val {hist['best_val_loss']:.4f}, {hist['train_seconds']:.0f}s", flush=True)
        runs.append({"model": model_name, "horizon": h, "seed": seed, "params": count_parameters(model),
                     "epochs": hist["epochs_run"], "best_val_loss": hist["best_val_loss"],
                     "train_seconds": hist["train_seconds"]})
        for split in SPLITS:
            sp = prep.splits[split]
            save_pred(cfg, model_name, h, seed, split, sp, prep.inverse_y(predict(model, sp.X, device)))
            if model_name == PROPOSED:                        # news inputs at their training mean
                Xm = sp.X.copy()
                Xm[:, :, [i for i, c in enumerate(prep.features) if c in NEWS_FEATURES]] = 0.0
                save_pred(cfg, model_name + "_masked", h, seed, split, sp,
                          prep.inverse_y(predict(model, Xm, device)))


def run_tabular(cfg, model_name, prep, h, runs) -> None:
    from oilfc.gdelt_bench import fit_ridge, fit_xgb, flat

    seeds = [0] if model_name == "ridge_news" else cfg["seeds"]
    for seed in seeds:
        model, info = fit_ridge(prep) if model_name == "ridge_news" else fit_xgb(prep, seed)
        print(f"  {model_name} h={h} seed {seed}: {info}", flush=True)
        runs.append({"model": model_name, "horizon": h, "seed": seed, **{k: json.dumps(v) if isinstance(v, dict)
                                                                         else v for k, v in info.items()}})
        for split in SPLITS:
            sp = prep.splits[split]
            save_pred(cfg, model_name, h, seed, split, sp, prep.inverse_y(model.predict(flat(sp.X))))


def run_arima(cfg, lv, preps: dict, runs) -> None:
    from oilfc.gdelt_bench import arima_forecasts

    a, hs = cfg["arima"], cfg["framing"]["horizons"]
    origins = sorted(set().union(*[set(preps[h].splits[s].origin_dates) for h in hs for s in SPLITS]))
    print(f"  arima: {len(origins)} origins, order {a['order']}, refit every {a['refit_every']}", flush=True)
    fc = arima_forecasts(lv, pd.DatetimeIndex(origins), cfg["split"]["first_origin"], a["order"], max(hs),
                         a["refit_every"])
    for h in hs:
        for split in SPLITS:
            sp = preps[h].splits[split]
            logp_hat = np.array([fc[o][h - 1] for o in sp.origin_dates])
            save_pred(cfg, "arima", h, 0, split, sp, logp_hat - np.log(sp.base_price))
    runs.append({"model": "arima", "origins": len(origins), "order": str(a["order"]),
                 "refit_every": a["refit_every"]})


def run_models(cfg, lv, models: list[str]) -> None:
    need = any(m in NEEDS_NEWS for m in models)
    news = news_or_placeholder(cfg, lv, need)
    feats = feature_frame(lv, news)
    for m in models:
        runs = []
        preps = {h: build_gdelt_datasets(cfg, lv, feats, cfg["configs"][CONFIG_OF[m]], h)
                 for h in cfg["framing"]["horizons"]}
        for h, p in preps.items():
            print(f"{m} h={h}: " + ", ".join(f"{s} {len(p.splits[s].y)}" for s in p.splits), flush=True)
        if m == "arima":
            run_arima(cfg, lv, preps, runs)
        else:
            for h, prep in preps.items():
                (run_gru if m.startswith("gru") else run_tabular)(cfg, m, prep, h, runs)
        pd.DataFrame(runs).to_csv(subdir(cfg, "results_dir", "runs") / f"{m}.csv", index=False)


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
def load_preds(cfg, model: str, h: int, split: str):
    """Seed-averaged forecast (mean predicted log return) and per-seed RMSEs; None if not run yet."""
    files = sorted(subdir(cfg, "results_dir", "predictions").glob(f"{model}_h{h}_s*_{split}.csv"))
    if not files:
        return None
    frames = [pd.read_csv(f, parse_dates=["origin_date", "target_date"]) for f in files]
    out = frames[0][["origin_date", "target_date", "base_price", "true_price"]].copy()
    out["pred_return"] = np.mean([f["pred_return"].values for f in frames], axis=0)
    out["pred_price"] = out["base_price"] * np.exp(out["pred_return"])
    seed_rmse = [float(np.sqrt(np.mean((f.true_price - f.pred_price) ** 2))) for f in frames]
    return out, seed_rmse


def evaluate(cfg) -> None:
    names = ALL_MODELS + [PROPOSED + "_masked"]
    rows, tests = [], []
    for split, label in PERIODS.items():
        for h in cfg["framing"]["horizons"]:
            P = {m: p for m in names if (p := load_preds(cfg, m, h, split)) is not None}
            if not P:
                continue
            ref = next(iter(P.values()))[0]
            for m, (df, _) in P.items():
                assert df["origin_date"].equals(ref["origin_date"]), f"{m} has different origins"
            y, rw = ref["true_price"].values, ref["base_price"].values
            moves, nonover = y - rw, np.arange(0, len(y), h)
            rows.append({"period": label, "horizon": h, "model": "random_walk", "n": len(y),
                         **all_metrics(y, rw, rw), "R2_OS_vs_RW": 0.0, "seeds": 0})
            F = {m: df["pred_price"].values for m, (df, _) in P.items()}
            for m, (df, seed_rmse) in P.items():
                pt = pesaran_timmermann(moves[nonover], (F[m] - rw)[nonover])
                rows.append({"period": label, "horizon": h, "model": m, "n": len(y), **all_metrics(y, F[m], rw),
                             "R2_OS_vs_RW": oos_r2(y, F[m], rw), "seeds": len(seed_rmse),
                             "seed_RMSE_min": min(seed_rmse), "seed_RMSE_max": max(seed_rmse),
                             "PT_p": pt["PT_p_value"], "hit_rate_nonoverlap": pt["hit_rate"]})

            def add(family, f1, f2, cw=False):
                dm = diebold_mariano(y, f1, f2, h=h)
                row = {"period": label, "family": family, "horizon": h, "DM": dm["DM"], "DM_p": dm["p_value"]}
                if cw:
                    c = clark_west(y, f2, f1, h=h)               # f2 = random walk (small model)
                    row.update(CW=c["CW"], CW_p=c["CW_p_value"])
                tests.append(row)

            for m in ALL_MODELS:
                if m in F:
                    add(f"{m} vs random_walk", F[m], rw, cw=True)
            if PROPOSED in F and PRICE_GRU in F:
                add(f"{PROPOSED} vs {PRICE_GRU} (PRIMARY)", F[PROPOSED], F[PRICE_GRU])
            if PROPOSED in F:
                add(f"{PROPOSED} vs news masked", F[PROPOSED], F[PROPOSED + "_masked"])
                for m in ("arima", "ridge_news", "xgb_news"):
                    if m in F:
                        add(f"{PROPOSED} vs {m}", F[PROPOSED], F[m])
    tests = pd.DataFrame(tests)
    if len(tests):
        for _, g in tests.groupby(["period", "family"]):
            tests.loc[g.index, "DM_p_holm"] = holm(g["DM_p"].values)
            if "CW_p" in g and g["CW_p"].notna().any():
                tests.loc[g.index, "CW_p_holm"] = holm(g["CW_p"].values)
    metrics = pd.DataFrame(rows)
    tdir = subdir(cfg, "results_dir", "tables")
    metrics.to_csv(tdir / "metrics.csv", index=False)
    tests.to_csv(tdir / "tests.csv", index=False)
    present = sorted(metrics["model"].unique()) if len(metrics) else []
    with open(tdir / "summary.md", "w") as fh:
        fh.write("# GDELT-enhanced GRU: results\n\n"
                 f"Models with predictions: {', '.join(present)}.\n"
                 "DM < 0: the first model is more accurate. CW > 0 favours the model over the random walk "
                 "(one-sided). p-values adjusted with Holm across the 3 horizons within each family.\n\n")
        fh.write(metrics.round(4).to_markdown(index=False) + "\n\n")
        fh.write(tests.round(4).to_markdown(index=False) + "\n")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(metrics.round(4).to_string(index=False))
        print(tests.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="data audit only (needs GDELT tone + volume)")
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS, help="models to train / fit")
    ap.add_argument("--evaluate", action="store_true", help="write tables from saved predictions")
    ap.add_argument("--threads", type=int, default=2, help="torch threads per process")
    ap.add_argument("--config", default="gdelt_config.yaml",
                    help="gdelt_config.yaml (sentiment design) or gdelt_attention_config.yaml (exploratory)")
    args = ap.parse_args()
    cfg = load_config(CODE_DIR / args.config)
    cfg["torch_threads"] = args.threads
    lv = load_market(cfg)
    if args.check:
        audit(cfg, lv)
    if args.models:
        if any(m in NEEDS_NEWS for m in args.models):
            audit(cfg, lv)
        run_models(cfg, lv, args.models)
    if args.evaluate:
        evaluate(cfg)


if __name__ == "__main__":
    main()
