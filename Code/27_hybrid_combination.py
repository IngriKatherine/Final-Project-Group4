"""
27_hybrid_combination.py  -  Adaptive forecast combination with an oil-fundamentals model (EXPLORATORY)

Design (fixed in hybrid_config.yaml before any combination was computed; see README_hybrid.md)
  1. ridge_fund: Ridge on a 30-day window of WTI returns + 6 oil fundamentals (Brent-WTI spread,
     heating-oil and gasoline cracks, EIA crude stocks: 4-week change and seasonal gap, OVX).
     Same samples, splits, scaling and alpha grid as ridge_news (oilfc/gdelt.py, oilfc/gdelt_bench.py).
  2. Members reused unchanged from results/gdelt_attention/predictions: arima, gru_price_only,
     gru_price_news (attention), ridge_news, xgb_news; plus ridge_fund. Seed-averaged.
  3. PRIMARY combination  cls_rw : constrained least squares, w >= 0, sum(w) <= 1, remainder on the
     random walk, re-estimated at every origin on the last 250 realised forecasts.
     Comparator         inverse_mse : Bates-Granger / Baumeister-Kilian weights, random walk in the pool.
  4. Evaluation as in 26_gdelt_gru.py: RMSE, MAE, out-of-sample R2 vs RW, DM (HLN, Bartlett),
     Clark-West vs RW (one-sided), Holm over the 3 horizons within each family, Pesaran-Timmermann.

Outputs
  results/hybrid/predictions/ridge_fund_h{h}_s0_{split}.csv
  results/hybrid/predictions/{cls_rw,inverse_mse}_h{h}_{split}.csv   (with the weights used)
  results/hybrid/tables/metrics.csv, tests.csv, weights_by_year.csv, summary.md
  results/hybrid/PREREGISTRATION.txt   SHA-256 of config and code, written before combining

Usage
  python 27_hybrid_combination.py --fit        # ridge_fund
  python 27_hybrid_combination.py --combine    # combinations + tables
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from oilfc.cra_metrics import holm, pesaran_timmermann
from oilfc.gdelt import build_gdelt_datasets
from oilfc.gdelt_bench import fit_ridge, flat
from oilfc.hybrid import build_fundamentals, combine
from oilfc.metrics import all_metrics, clark_west, diebold_mariano, oos_r2
from oilfc.utils import CODE_DIR, load_config, path

SPLITS = ("val", "test", "holdout")
PERIODS = {"test": "2023-2025 (examined before)", "holdout": "2026 (examined before)"}
PRIMARY, COMPARATOR = "cls_rw", "inverse_mse"
TEAM_MODEL = "gru_price_only"


def subdir(cfg, name):
    d = path(cfg, "results_dir") / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_market(cfg) -> pd.DataFrame:
    return pd.read_csv(CODE_DIR / cfg["paths"]["market_levels"], index_col=0, parse_dates=True)


# -----------------------------------------------------------------------------
# 1. Fundamentals model
# -----------------------------------------------------------------------------
def fit_fundamentals(cfg) -> None:
    lv = load_market(cfg)
    feats = build_fundamentals(cfg, lv)
    feats.to_csv(subdir(cfg, "processed") / "fundamentals.csv")
    runs = []
    for h in cfg["framing"]["horizons"]:
        prep = build_gdelt_datasets(cfg, lv, feats, cfg["fundamentals"]["features"], h)
        model, info = fit_ridge(prep)
        print(f"ridge_fund h={h}: {info}  " + ", ".join(f"{s} {len(prep.splits[s].y)}" for s in prep.splits))
        runs.append({"model": "ridge_fund", "horizon": h, **info})
        for split in SPLITS:
            sp = prep.splits[split]
            r = prep.inverse_y(model.predict(flat(sp.X)))
            pd.DataFrame({"origin_date": sp.origin_dates, "target_date": sp.target_dates,
                          "base_price": sp.base_price, "true_price": sp.true_price,
                          "pred_return": r, "pred_price": sp.base_price * np.exp(r)}
                         ).to_csv(subdir(cfg, "predictions") / f"ridge_fund_h{h}_s0_{split}.csv", index=False)
    pd.DataFrame(runs).to_csv(subdir(cfg, "runs") / "ridge_fund.csv", index=False)


# -----------------------------------------------------------------------------
# 2. Combination
# -----------------------------------------------------------------------------
def member_dir(cfg, m):
    return subdir(cfg, "predictions") if m == "ridge_fund" else CODE_DIR / cfg["paths"]["members_dir"]


def load_member(cfg, m, h) -> pd.DataFrame:
    """Seed-averaged forecasts of one member over val + test + holdout, sorted by origin."""
    parts = []
    for split in SPLITS:
        files = sorted(member_dir(cfg, m).glob(f"{m}_h{h}_s*_{split}.csv"))
        if not files:
            raise FileNotFoundError(f"no predictions for {m} h={h} {split}")
        fr = [pd.read_csv(f, parse_dates=["origin_date", "target_date"]) for f in files]
        d = fr[0][["origin_date", "target_date", "base_price", "true_price"]].copy()
        d["pred_return"] = np.mean([f["pred_return"].values for f in fr], axis=0)
        d["split"] = split
        parts.append(d)
    return pd.concat(parts, ignore_index=True).sort_values("origin_date", ignore_index=True)


def preregister(cfg) -> None:
    f = path(cfg, "results_dir") / "PREREGISTRATION.txt"
    if f.exists():
        return
    lines = [f"written {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} before the first combination"]
    for name in ("hybrid_config.yaml", "27_hybrid_combination.py", "oilfc/hybrid.py"):
        lines.append(f"{hashlib.sha256((CODE_DIR / name).read_bytes()).hexdigest()}  {name}")
    f.write_text("\n".join(lines) + "\n")


def run_combinations(cfg) -> dict:
    c = cfg["combination"]
    out = {}
    for h in cfg["framing"]["horizons"]:
        M = {m: load_member(cfg, m, h) for m in c["members"]}
        ref = M[c["members"][0]]
        for m, d in M.items():
            if not (d["origin_date"].equals(ref["origin_date"]) and d["split"].equals(ref["split"])):
                raise ValueError(f"{m} h={h}: origins differ from {c['members'][0]}")
        y = np.log(ref["true_price"] / ref["base_price"]).values
        F = np.column_stack([M[m]["pred_return"].values for m in c["members"]])
        origin, target = pd.DatetimeIndex(ref["origin_date"]), pd.DatetimeIndex(ref["target_date"])
        ev = ref["split"].isin(list(PERIODS)).values
        out[h] = {"ref": ref, "y": y, "F": F, "ev": ev}
        for method in (PRIMARY, COMPARATOR):
            pred, W = combine(origin, target, y, F, ev, method, c["window"], c["min_obs"])
            d = ref.loc[ev, ["origin_date", "target_date", "base_price", "true_price", "split"]].copy()
            d["pred_return"] = pred
            d["pred_price"] = d["base_price"] * np.exp(pred)
            for j, m in enumerate(c["members"]):
                d[f"w_{m}"] = W[:, j]
            d["w_random_walk"] = 1 - W.sum(1)
            d.to_csv(subdir(cfg, "predictions") / f"{method}_h{h}.csv", index=False)
            out[h][method] = d
            print(f"{method} h={h}: mean weights " + json.dumps(
                {k: round(float(v), 3) for k, v in d.filter(like="w_").mean().items()}), flush=True)
    return out


# -----------------------------------------------------------------------------
# 3. Evaluation
# -----------------------------------------------------------------------------
def evaluate(cfg, out: dict) -> None:
    members = cfg["combination"]["members"]
    rows, tests, wrows = [], [], []
    for split, label in PERIODS.items():
        for h, o in out.items():
            m_ev = (o["ref"]["split"] == split).values
            sel = o["ref"].loc[m_ev]
            y, rw = sel["true_price"].values, sel["base_price"].values
            F = {m: rw * np.exp(o["F"][m_ev, j]) for j, m in enumerate(members)}
            for meth in (PRIMARY, COMPARATOR):
                d = o[meth][o[meth]["split"] == split]
                assert d["origin_date"].values.tolist() == sel["origin_date"].values.tolist()
                F[meth] = d["pred_price"].values
                wrows.append({"period": label, "horizon": h, "method": meth,
                              **d.filter(like="w_").mean().round(4).to_dict(),
                              "share_origins_all_RW": float((d["w_random_walk"] > 1 - 1e-6).mean())})
            moves, nonover = y - rw, np.arange(0, len(y), h)
            rows.append({"period": label, "horizon": h, "model": "random_walk", "n": len(y),
                         **all_metrics(y, rw, rw), "R2_OS_vs_RW": 0.0})
            for m, f in F.items():
                pt = pesaran_timmermann(moves[nonover], (f - rw)[nonover])
                rows.append({"period": label, "horizon": h, "model": m, "n": len(y), **all_metrics(y, f, rw),
                             "R2_OS_vs_RW": oos_r2(y, f, rw), "PT_p": pt["PT_p_value"],
                             "hit_rate_nonoverlap": pt["hit_rate"]})

            def add(family, f1, f2, cw=False):
                dm = diebold_mariano(y, f1, f2, h=h)
                row = {"period": label, "family": family, "horizon": h, "DM": dm["DM"], "DM_p": dm["p_value"]}
                if cw:
                    cwr = clark_west(y, f2, f1, h=h)
                    row.update(CW=cwr["CW"], CW_p=cwr["CW_p_value"])
                tests.append(row)

            add(f"{PRIMARY} vs random_walk (PRIMARY)", F[PRIMARY], rw, cw=True)
            add(f"{COMPARATOR} vs random_walk", F[COMPARATOR], rw, cw=True)
            add("ridge_fund vs random_walk", F["ridge_fund"], rw, cw=True)
            add(f"{PRIMARY} vs {TEAM_MODEL}", F[PRIMARY], F[TEAM_MODEL])
            add(f"{PRIMARY} vs {COMPARATOR}", F[PRIMARY], F[COMPARATOR])
    tests = pd.DataFrame(tests)
    for _, g in tests.groupby(["period", "family"]):
        tests.loc[g.index, "DM_p_holm"] = holm(g["DM_p"].values)
        if g["CW_p"].notna().any():
            tests.loc[g.index, "CW_p_holm"] = holm(g["CW_p"].values)
    metrics, weights = pd.DataFrame(rows), pd.DataFrame(wrows)

    # weights by calendar year of the origin (how the combination evolved)
    by_year = []
    for h, o in out.items():
        for meth in (PRIMARY, COMPARATOR):
            d = o[meth]
            g = d.groupby(d["origin_date"].dt.year)[[c for c in d if c.startswith("w_")]].mean()
            by_year.append(g.round(3).assign(horizon=h, method=meth).reset_index())
    by_year = pd.concat(by_year)

    tdir = subdir(cfg, "tables")
    metrics.to_csv(tdir / "metrics.csv", index=False)
    tests.to_csv(tdir / "tests.csv", index=False)
    weights.to_csv(tdir / "weights.csv", index=False)
    by_year.to_csv(tdir / "weights_by_year.csv", index=False)
    with open(tdir / "summary.md", "w") as fh:
        fh.write("# Adaptive forecast combination: results (EXPLORATORY, periods examined before)\n\n"
                 "DM < 0: first model more accurate. CW > 0 favours the model over the random walk (one-sided). "
                 "Holm over the 3 horizons within each family.\n\n")
        for t in (metrics, tests, weights, by_year):
            fh.write(t.round(4).to_markdown(index=False) + "\n\n")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(metrics.round(4).to_string(index=False))
        print(tests.round(4).to_string(index=False))
        print(by_year.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true", help="fit the fundamentals Ridge")
    ap.add_argument("--combine", action="store_true", help="combinations and tables")
    args = ap.parse_args()
    cfg = load_config(CODE_DIR / "hybrid_config.yaml")
    if args.fit:
        fit_fundamentals(cfg)
    if args.combine:
        preregister(cfg)
        evaluate(cfg, run_combinations(cfg))


if __name__ == "__main__":
    main()
