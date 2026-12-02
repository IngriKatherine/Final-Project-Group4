"""
f02_ensemble.py  -  Combine every member into one oil price forecast (level 1) and score it

Input: results/base/<member>_h<h>.csv from f01 (log-return forecasts on the blend period and test).
All combiners work on log returns r_hat = sum_j w_j r_hat_j, then P_hat = P_t exp(r_hat).
Scores are reported for the whole test (2026) and for the Hormuz shock (targets from 28 Feb 2026).

Combiners (weights fitted on the BLEND period only, then frozen for the test, except online):
    equal               1/m each - the "forecast combination puzzle" benchmark, often hard to beat
    median              median of the members, robust to one member going wild
    best_single         the member with the lowest blend-year MSE (model selection, not combination)
    inverse_mse         w_j ~ 1 / MSE_j on the blend year (Bates & Granger 1969)
    stack               min MSE on the blend year with w_j >= 0 and sum w_j = 1 (constrained stacking)
    stack_shrunk        shrink x stack + (1 - shrink) x equal - stacking with fewer ways to overfit
    online_inverse_mse  inverse_mse re-estimated every day from the last N forecasts whose target
                        date has passed (no look-ahead), so the weights follow regime changes

The super-model forecast is ensemble.final in config_final.yaml, fixed before the test is seen.

Outputs
    results/ensemble/predictions_h<h>.csv    every member and combiner, blend + test
    results/ensemble/weights_h<h>.csv        static weights per combiner
    results/ensemble/online_weights_h<h>.csv daily weights of online_inverse_mse
    results/final_forecast_h<h>.csv          the super model only (origin, target, base, pred, true)
    results/tables/ensemble_metrics.csv/.md  test metrics: RMSE, MAE, MAPE, DirAcc, R2_oos vs RW,
                                             DM vs random walk and vs the best single member

Usage
    python f02_ensemble.py
    python f02_ensemble.py --horizons 1 5
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import base_file, label_period, load_cfgs, member_name, out

SHOCK = pd.Timestamp("2026-02-28")   # Hormuz: tanker traffic collapses (satellite supply series)

from oilfc.metrics import all_metrics, diebold_mariano, oos_r2  # noqa: E402


# ----------------------------------------------------------------------------- data
def load_members(fcfg, h) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Inner join of all members on origin date -> (info frame, forecast matrix, member names)."""
    info, preds, names = None, {}, []
    for m in fcfg["members"]:
        f = base_file(m, h)
        if not f.exists():
            print(f"   [missing] {f.name} - run f01 first; left out of the h{h} ensemble")
            continue
        df = pd.read_csv(f, parse_dates=["origin_date", "target_date"]).set_index("origin_date")
        name = member_name(m)
        names.append(name)
        preds[name] = df["pred_ret"]
        if info is None:
            info = df[["target_date", "base_price", "true_price"]]
        else:
            info = info.join(df[[]], how="inner")
    if len(names) < 2:
        raise SystemExit(f"h{h}: need at least two members, found {names}")
    F = pd.DataFrame(preds).dropna()
    info = info.loc[info.index.intersection(F.index)].sort_index()
    F = F.loc[info.index]
    print(f"h{h}: {len(names)} members, {len(F)} common origins {F.index[0].date()} .. {F.index[-1].date()}")
    return info.reset_index(), F.reset_index(drop=True), names


# ----------------------------------------------------------------------------- weights
def simplex_ls(F: np.ndarray, y: np.ndarray) -> np.ndarray:
    """argmin ||y - F w||^2 subject to w >= 0, sum w = 1."""
    m = F.shape[1]
    res = minimize(lambda w: np.mean((y - F @ w) ** 2), np.full(m, 1 / m), method="SLSQP",
                   bounds=[(0, 1)] * m, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def static_weights(F_bl: np.ndarray, y_bl: np.ndarray, names: list[str], shrink: float) -> dict[str, np.ndarray]:
    m = len(names)
    mse = ((F_bl - y_bl[:, None]) ** 2).mean(0)
    eq = np.full(m, 1 / m)
    best = np.zeros(m); best[mse.argmin()] = 1
    inv = (1 / mse) / (1 / mse).sum()
    st = simplex_ls(F_bl, y_bl)
    return {"equal": eq, "best_single": best, "inverse_mse": inv, "stack": st,
            "stack_shrunk": shrink * st + (1 - shrink) * eq}


def online_inverse_mse(info: pd.DataFrame, F: np.ndarray, y: np.ndarray, window: int, min_obs: int) -> np.ndarray:
    """Weights for each row from the last `window` forecasts already realised at its origin."""
    n, m = F.shape
    sq = (F - y[:, None]) ** 2
    csum = np.vstack([np.zeros(m), np.cumsum(sq, 0)])
    # rows are sorted by origin, so target dates are sorted too: count realised rows per origin
    k = np.searchsorted(info["target_date"].values, info["origin_date"].values, side="right")
    W = np.full((n, m), 1 / m)
    for i in range(n):
        lo = max(0, k[i] - window)
        if k[i] - lo >= min_obs:
            mse = (csum[k[i]] - csum[lo]) / (k[i] - lo)
            W[i] = (1 / mse) / (1 / mse).sum()
    return W


# ----------------------------------------------------------------------------- one horizon
def run_horizon(fcfg, h) -> tuple[pd.DataFrame, str]:
    e = fcfg["ensemble"]
    info, F_df, names = load_members(fcfg, h)
    F = F_df.values
    y = np.log(info.true_price / info.base_price).values
    period = label_period(info, fcfg).values
    bl, te = period == "blend", period == "test"
    print(f"   blend {bl.sum()} rows, test {te.sum()} rows")

    W = static_weights(F[bl], y[bl], names, e["shrink"])
    comb = {k: F @ w for k, w in W.items()}
    comb["median"] = np.median(F, 1)
    W_on = online_inverse_mse(info, F, y, e["online_window"], e["online_min_obs"])
    comb["online_inverse_mse"] = (W_on * F).sum(1)
    comb = {k: comb[k] for k in e["combiners"] if k in comb}

    pd.DataFrame(W, index=names).T.loc[[k for k in W if k in comb]].round(4).to_csv(out("ensemble", f"weights_h{h}.csv"))
    pd.concat([info[["origin_date"]], pd.DataFrame(W_on, columns=names).round(4)], axis=1) \
        .to_csv(out("ensemble", f"online_weights_h{h}.csv"), index=False)
    print("   blend-year weights:\n" + pd.DataFrame(W, index=names).loc[:, [k for k in W if k in comb]]
          .round(3).to_string().replace("\n", "\n      "))

    pred = info.copy()
    pred["period"] = period
    for name, col in [*zip(names, F.T), *comb.items()]:
        pred[name] = info.base_price * np.exp(col)
    pred.to_csv(out("ensemble", f"predictions_h{h}.csv"), index=False)

    final = e["final"]
    fin = pred.loc[te, ["origin_date", "target_date", "base_price", "true_price", final]] \
        .rename(columns={final: "pred_price"})
    fin.to_csv(out(f"final_forecast_h{h}.csv"), index=False)

    # --- test scores: whole test, and the Hormuz shock (targets from 28 Feb 2026) ---------
    mse_bl = {n: float(((pred.loc[bl, n] - pred.loc[bl, "true_price"]) ** 2).mean()) for n in names}
    best_member = min((n for n in names if n != "rw_price_only"), key=mse_bl.get)
    rows = []
    windows = {"test": te, "since_2026-02-28": te & (pred.target_date >= SHOCK).values}
    for window, mask in windows.items():
        t = pred[mask]
        if len(t) < 2 * h + 5:
            continue
        rw = t["rw_price_only"] if "rw_price_only" in t else t.base_price
        for name in [*names, *comb]:
            r = {"horizon": h, "window": window, "n": len(t), "model": name,
                 "kind": "member" if name in names else "ensemble", "is_final": name == final,
                 **all_metrics(t.true_price, t[name], t.base_price),
                 "R2_oos_vs_RW": oos_r2(t.true_price, t[name], rw)}
            if name != "rw_price_only":
                dm = diebold_mariano(t.true_price, t[name], rw, h=h)
                r.update(DM_vs_RW=dm["DM"], p_vs_RW=dm["p_value"])
            if name != best_member:
                dm = diebold_mariano(t.true_price, t[name], t[best_member], h=h)
                r.update(DM_vs_best_member=dm["DM"], p_vs_best_member=dm["p_value"])
            rows.append(r)
    res = pd.DataFrame(rows)
    res["best_member_on_blend"] = best_member   # best non-RW member (DM reference)
    return res, final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizons", nargs="*", type=int)
    args = ap.parse_args()
    cfg, fcfg = load_cfgs()
    tables = []
    for h in args.horizons or fcfg["horizons"]:
        res, final = run_horizon(fcfg, h)
        tables.append(res)
        for window, g in res.groupby("window", sort=False):
            show = g.sort_values("RMSE")[["model", "kind", "RMSE", "MAE", "DirAcc", "R2_oos_vs_RW", "DM_vs_RW", "p_vs_RW"]]
            print(f"\n   {window.upper()} h{h}, n = {g.n.iloc[0]} (final = {final}; best non-RW member on blend = "
                  f"{g.best_member_on_blend.iloc[0]})\n      "
                  + show.round(4).to_string(index=False).replace("\n", "\n      ") + "\n")
    allres = pd.concat(tables)
    allres.to_csv(out("tables", "ensemble_metrics.csv"), index=False)
    out("tables", "ensemble_metrics.md").write_text(allres.round(4).to_markdown(index=False))
    print(f"-> {out('tables', 'ensemble_metrics.csv')}")


if __name__ == "__main__":
    main()
