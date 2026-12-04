"""
12_vol_forecast.py  -  Forecasting RISK instead of price: realized volatility of WTI

Proof of concept with the data already in the project (no new downloads). The price
results say the DIRECTION of oil is close to unpredictable; volatility clusters, so the
SIZE of future moves should be predictable. This script tests whether LSTM/GRU networks
forecast it better than the standard volatility models.

Target (origin t, horizon h, h = 5 and 20 business days)
    RV_t,h = sqrt( 252/h * sum_{i=1..h} r_{t+i}^2 )      annualized realized vol, %
    r = 100 x daily log return of WTI (20 Apr 2020 handled by data.negative_price_policy)
    networks are trained on log RV (Gaussian-ish, positive after exp)

Inputs to the networks (30-day windows, scaler fit on train rows)
    returns          r, |r|
    returns_vix_reg  r, |r|, log VIX, change in log VIX, P(stressed regime) from 10_regimes.py

Benchmarks (all known at the origin, all estimated on TRAIN data only)
    Naive          last 22-day realized vol
    HAR            log RV_future on log daily / weekly / monthly past vol (Corsi 2009), OLS
    GARCH(1,1)     Gaussian MLE on train returns, h-step variance from the fitted recursion
    GJR-GARCH      GARCH with a bigger response to negative returns (leverage effect)
    Markov-switch  10_regimes.py: filtered regime probabilities x transition matrix^k x regime variances

Log-target models (networks, HAR) are converted to variance with Duan's smearing factor,
estimated on the TRAINING period (as in Duan 1983), so every model is scored as a variance forecast.
The 2019-2021 validation block (COVID) is NOT used for it: it would inflate every log forecast.

Scoring on the test period (2022-2025, split by target date as in the rest of the project)
    QLIKE = s2/f2 - log(s2/f2) - 1   (robust loss for variance forecasts, Patton 2011)
    RMSE of annualized vol (percentage points)
    Diebold-Mariano on the QLIKE differences (Newey-West, HLN), Holm-corrected over all
    network-vs-benchmark pairs; QLIKE in calm and stressed regimes at the origin

Outputs
    results/predictions_vol/<model>_h<h>.csv      origin_date, target_date, rv_true, rv_pred
    results/tables/vol_forecast.csv / .md         losses per model and horizon
    results/tables/vol_forecast_dm.csv / .md      networks vs benchmarks
    results/figures/vol_forecast_h<h>.png

Usage
    python 10_regimes.py          # first (P(stressed) and the regime parameters)
    python 12_vol_forecast.py
"""
from __future__ import annotations

import argparse
import types

import numpy as np
import pandas as pd
from scipy import optimize, stats

from oilfc.data import load_levels, load_regime_feature, torch_loader
from oilfc.metrics import _newey_west_var
from oilfc.models import build_model
from oilfc.train import predict, train_model
from oilfc.utils import get_device, import_script, load_config, override, path, set_seed

ANN = 252
VOL_FLOOR = 1.0        # % annualized: floor before logs (runs of unchanged prices give RV = 0)
INPUT_SETS = {"returns": ["r", "abs_r"],
              "returns_vix_reg": ["r", "abs_r", "log_vix", "dlog_vix", "P_STRESS"]}
LABELS = {"naive": "Naive (22-day RV)", "har": "HAR-RV", "garch": "GARCH(1,1)", "gjr": "GJR-GARCH",
          "ms": "Markov-switching"}


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def load_returns(cfg) -> tuple[pd.Series, pd.DataFrame]:
    reg = import_script("10_regimes.py")
    levels = load_levels(cfg)
    price = reg.apply_price_policy(levels[cfg["data"]["target"]].dropna(), cfg)
    r = (100 * np.log(price).diff()).dropna().rename("r")
    feats = pd.DataFrame({"r": r, "abs_r": r.abs()})
    vix = np.log(levels["VIX"].reindex(r.index).ffill())
    feats["log_vix"], feats["dlog_vix"] = vix, vix.diff()
    feats["P_STRESS"] = load_regime_feature(cfg, r.index)
    return r, feats.dropna()


def future_rv(r: pd.Series, h: int) -> pd.Series:
    """Annualized realized vol over t+1..t+h, indexed by origin t."""
    return np.sqrt(ANN / h * (r ** 2).rolling(h).sum().shift(-h))


def past_rv(r: pd.Series, n: int) -> pd.Series:
    return np.sqrt(ANN / n * (r ** 2).rolling(n).sum())


def split_masks(cfg, target_dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    tr, va = pd.Timestamp(cfg["split"]["train_end"]), pd.Timestamp(cfg["split"]["val_end"])
    return {"train": target_dates <= tr, "val": (target_dates > tr) & (target_dates <= va), "test": target_dates > va}


# -----------------------------------------------------------------------------
# Benchmarks
# -----------------------------------------------------------------------------
def garch_fit(r: np.ndarray, gjr: bool) -> np.ndarray:
    """Gaussian MLE of r_t = mu + e_t, s2_t = w + a e2_{t-1} + g e2_{t-1} 1[e<0] + b s2_{t-1}."""
    def nll(theta):
        mu, w, a, g, b = theta if gjr else (*theta[:3], 0.0, theta[3])
        if w <= 0 or a < 0 or b < 0 or g < 0 or a + g / 2 + b >= 0.999:
            return 1e10
        s2 = garch_filter(r, mu, w, a, g, b)
        e2 = (r - mu) ** 2
        return 0.5 * np.sum(np.log(2 * np.pi * s2) + e2 / s2)
    v = r.var()
    x0 = [r.mean(), 0.05 * v, 0.05, 0.05, 0.9] if gjr else [r.mean(), 0.05 * v, 0.08, 0.9]
    res = optimize.minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-8})
    return res.x if gjr else np.array([*res.x[:3], 0.0, res.x[3]])


def garch_filter(r: np.ndarray, mu, w, a, g, b) -> np.ndarray:
    """s2[t] = conditional variance of r[t] given r[..t-1]."""
    e = r - mu
    s2 = np.empty(len(r))
    s2[0] = e.var()
    for t in range(1, len(r)):
        s2[t] = w + (a + g * (e[t - 1] < 0)) * e[t - 1] ** 2 + b * s2[t - 1]
    return s2


def garch_forecast(r: pd.Series, params, h: int) -> pd.Series:
    """Annualized vol forecast for t+1..t+h made at t (uses r up to t only)."""
    mu, w, a, g, b = params
    e = (r - mu).to_numpy()
    s2 = garch_filter(r.to_numpy(), mu, w, a, g, b)
    s2_next = w + (a + g * (e < 0)) * e ** 2 + b * s2                 # variance of r_{t+1}, known at t
    phi = a + g / 2 + b
    lr = w / (1 - phi)
    # E[s2_{t+k} | t] = lr + phi^(k-1) (s2_{t+1} - lr); summed over k = 1..h
    total = h * lr + (s2_next - lr) * (phi ** np.arange(h)).sum()
    return pd.Series(np.sqrt(ANN / h * total), index=r.index)


def ms_forecast(cfg, idx: pd.DatetimeIndex, h: int) -> pd.Series:
    """Expected annualized vol over t+1..t+h from the 2-regime model of 10_regimes.py."""
    par = pd.read_csv(path(cfg, "results_dir", "tables", "regimes_params.csv")).set_index("regime")
    names = list(par.index)                                           # calm ... stressed
    var = (par["daily_vol_pct"] ** 2).to_numpy()
    P = par[[f"p_to_{n}" for n in names]].to_numpy()                  # row i: from regime i
    p_stress = pd.read_csv(path(cfg, "results_dir", "regimes", "regime_probs.csv"),
                           index_col=0, parse_dates=True)["p_stress_filtered"].reindex(idx).to_numpy()
    pi = np.column_stack([1 - p_stress, p_stress]) if len(names) == 2 else None
    total, Pk = np.zeros(len(idx)), np.eye(len(names))
    for _ in range(h):
        Pk = Pk @ P
        total += (pi @ Pk) @ var
    return pd.Series(np.sqrt(ANN / h * total), index=idx)


def har_fit_predict(r: pd.Series, y_log: pd.Series, train: pd.Series) -> pd.Series:
    X = pd.DataFrame({"d": np.log(past_rv(r, 1).clip(lower=VOL_FLOOR)),
                      "w": np.log(past_rv(r, 5).clip(lower=VOL_FLOOR)),
                      "m": np.log(past_rv(r, 22).clip(lower=VOL_FLOOR))})
    X.insert(0, "c", 1.0)
    ok = X.notna().all(axis=1) & y_log.notna()
    fit = ok & train
    beta, *_ = np.linalg.lstsq(X[fit].to_numpy(), y_log[fit].to_numpy(), rcond=None)
    return pd.Series(X.to_numpy() @ beta, index=X.index)


# -----------------------------------------------------------------------------
# Networks
# -----------------------------------------------------------------------------
def windows(F: np.ndarray, idx: np.ndarray, L: int) -> np.ndarray:
    return np.stack([F[i - L + 1: i + 1] for i in idx]).astype(np.float32)


def train_networks(cfg, feats, y_log, tdates, masks, h, models, seeds, device) -> dict:
    """{(model, input_set): (seed-averaged log-vol forecasts for all valid origins, per-seed list)}."""
    from sklearn.preprocessing import StandardScaler
    L = cfg["framing"]["lookback"]
    train_rows = feats.index <= pd.Timestamp(cfg["split"]["train_end"])
    valid = np.arange(L - 1, len(feats))
    valid = valid[np.isfinite(y_log.to_numpy()[valid])]
    m_split = {k: v[valid] for k, v in masks.items()}
    y_sc = StandardScaler().fit(y_log.to_numpy()[valid][m_split["train"]].reshape(-1, 1))
    out = {}
    for name, cols in INPUT_SETS.items():
        F = StandardScaler().fit(feats.loc[train_rows, cols]).transform(feats[cols]).astype(np.float32)
        X = windows(F, valid, L)
        y = y_sc.transform(y_log.to_numpy()[valid].reshape(-1, 1)).ravel().astype(np.float32)
        tr = types.SimpleNamespace(X=X[m_split["train"]], y=y[m_split["train"]])
        va = types.SimpleNamespace(X=X[m_split["val"]], y=y[m_split["val"]])
        for model_type in models:
            c = override(cfg, **{"model.type": model_type})
            per_seed = []
            for s in seeds:
                set_seed(s)
                net = build_model(c, n_features=len(cols))
                t = c["training"]
                net, _ = train_model(net, torch_loader(tr, t["batch_size"], shuffle=True),
                                     torch_loader(va, t["batch_size"], shuffle=False), c, device, verbose=False)
                per_seed.append(y_sc.inverse_transform(predict(net, X, device).reshape(-1, 1)).ravel())
                print(f"    h={h} {model_type}/{name} seed {s} done", flush=True)
            avg = pd.Series(np.mean(per_seed, axis=0), index=feats.index[valid])
            out[(model_type, name)] = (avg, [pd.Series(p, index=feats.index[valid]) for p in per_seed])
    return out


# -----------------------------------------------------------------------------
# Scoring
# -----------------------------------------------------------------------------
def qlike(rv_true, rv_pred):
    ratio = (np.maximum(rv_true, VOL_FLOOR) / rv_pred) ** 2
    return ratio - np.log(ratio) - 1


def dm_loss(l1: np.ndarray, l2: np.ndarray, h: int) -> tuple[float, float]:
    """Diebold-Mariano on a loss differential (negative = model 1 better), HLN-corrected."""
    d = l1 - l2
    n, var = len(d), _newey_west_var(d, h)
    if var <= 0:
        return np.nan, np.nan
    stat = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n) * d.mean() / np.sqrt(var)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def smear(y_log_pred: pd.Series, rv_true: pd.Series, fit_mask: pd.Series) -> pd.Series:
    """exp(log-vol forecast) x Duan smearing factor estimated on training origins."""
    m = fit_mask & y_log_pred.notna() & rv_true.notna()
    c = np.mean((rv_true[m] ** 2) / np.exp(2 * y_log_pred[m]))
    return np.sqrt(np.exp(2 * y_log_pred) * c)


# -----------------------------------------------------------------------------
def plot(file, test_idx, rv, fc: dict, h: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    colors = {"Realized": "#8a8984", "LSTM / returns_vix_reg": "#2a78d6", "GARCH(1,1)": "#eb6834", "HAR-RV": "#1baf7a"}
    fig, ax = plt.subplots(figsize=(11, 4.5), facecolor=surface)
    ax.set_facecolor(surface)
    ax.plot(test_idx, rv.reindex(test_idx), color=colors["Realized"], lw=0.9, label=f"Realized vol, next {h} days")
    for k in ("HAR-RV", "GARCH(1,1)", "LSTM / returns_vix_reg"):
        if k in fc:
            ax.plot(test_idx, fc[k].reindex(test_idx), color=colors[k], lw=1.6, label=f"{k} forecast")
    ax.set_ylabel("annualized volatility, %", color=ink2, fontsize=9)
    ax.set_title(f"WTI volatility over the next {h} business days: forecasts made on each date (test period)",
                 loc="left", color=ink, fontsize=10)
    ax.grid(axis="y", color=grid, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(ink2)
    ax.tick_params(colors=ink2, labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=150, facecolor=surface)
    plt.close(fig)


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--models", nargs="+", default=["lstm", "gru"])
    ap.add_argument("--seeds", nargs="+", type=int, default=cfg["experiments"]["seeds"])
    args = ap.parse_args()

    device = get_device()
    r, feats = load_returns(cfg)
    regime_at = pd.read_csv(path(cfg, "results_dir", "regimes", "regime_probs.csv"),
                            index_col=0, parse_dates=True)["regime_filtered"]
    train_r = r[r.index <= pd.Timestamp(cfg["split"]["train_end"])].to_numpy()
    garch_p = {k: garch_fit(train_r, gjr=(k == "gjr")) for k in ("garch", "gjr")}
    for k, p in garch_p.items():
        print(f"{LABELS[k]}: mu={p[0]:.4f} w={p[1]:.4f} a={p[2]:.4f} g={p[3]:.4f} b={p[4]:.4f} "
              f"persistence={p[2] + p[3] / 2 + p[4]:.4f}")

    pdir = path(cfg, "results_dir", "predictions_vol")
    pdir.mkdir(parents=True, exist_ok=True)
    rows, dm_rows, figs = [], [], {}
    for h in args.horizons:
        idx = feats.index
        rv = future_rv(r, h).reindex(idx)
        tdates = pd.DatetimeIndex(pd.Series(r.index, index=r.index).shift(-h).reindex(idx).values)
        masks = split_masks(cfg, tdates)
        fit_mask = pd.Series(masks["train"], index=idx)
        y_log = np.log(rv.clip(lower=VOL_FLOOR))

        har_train = pd.Series(split_masks(cfg, pd.DatetimeIndex(r.index.to_series().shift(-h).values))["train"],
                              index=r.index)
        har_log = har_fit_predict(r, np.log(future_rv(r, h).clip(lower=VOL_FLOOR)), har_train)
        fc = {"naive": past_rv(r, 22).reindex(idx),
              "har": smear(har_log.reindex(idx), rv, fit_mask),
              "garch": garch_forecast(r, garch_p["garch"], h).reindex(idx),
              "gjr": garch_forecast(r, garch_p["gjr"], h).reindex(idx),
              "ms": ms_forecast(cfg, idx, h)}
        nets = train_networks(cfg, feats, y_log, tdates, masks, h, args.models, args.seeds, device)
        seed_q = {}
        for (m, name), (avg, per_seed) in nets.items():
            key = f"{m}_{name}"
            fc[key] = smear(avg.reindex(idx), rv, fit_mask)
            LABELS[key] = f"{m.upper()} / {name}"
            seed_q[key] = [smear(p.reindex(idx), rv, fit_mask) for p in per_seed]

        test = pd.Series(masks["test"], index=idx) & rv.notna()
        for k in fc:
            test &= fc[k].notna()
        tidx = idx[test.to_numpy()]
        y = rv[tidx].to_numpy()
        losses = {}
        for k, f in fc.items():
            p = f[tidx].to_numpy()
            losses[k] = qlike(y, p)
            row = {"horizon": h, "model": LABELS[k], "n": len(tidx), "QLIKE": losses[k].mean(),
                   "RMSE_vol_pp": float(np.sqrt(np.mean((y - p) ** 2))),
                   "mean_pred_vol": float(p.mean()), "mean_true_vol": float(y.mean())}
            reg = regime_at.reindex(tidx).to_numpy()
            for name in ("calm", "stressed"):
                row[f"QLIKE_{name}"] = float(losses[k][reg == name].mean())
            if k in seed_q:
                qs = [qlike(y, s[tidx].to_numpy()).mean() for s in seed_q[k]]
                row["QLIKE_seed_mean"], row["QLIKE_seed_std"] = float(np.mean(qs)), float(np.std(qs))
            rows.append(row)
            pd.DataFrame({"origin_date": tidx, "target_date": tdates[test.to_numpy()],
                          "rv_true": y, "rv_pred": p}).to_csv(pdir / f"{k}_h{h}.csv", index=False)
        for k in [k for k in fc if "_" in k]:                         # networks
            for b in LABELS.keys() & {"naive", "har", "garch", "gjr", "ms"}:
                stat, pval = dm_loss(losses[k], losses[b], h)
                dm_rows.append({"horizon": h, "network": LABELS[k], "benchmark": LABELS[b],
                                "QLIKE_ratio": losses[k].mean() / losses[b].mean(), "DM": stat, "p": pval})
        figs[h] = (tidx, rv, {LABELS[k]: fc[k] for k in fc})

    tab = pd.DataFrame(rows)
    dm = pd.DataFrame(dm_rows)
    from statsmodels.stats.multitest import multipletests
    dm["p_holm"] = multipletests(dm["p"].fillna(1), method="holm")[1]
    tdir = path(cfg, "results_dir", "tables")
    tab.to_csv(tdir / "vol_forecast.csv", index=False)
    dm.to_csv(tdir / "vol_forecast_dm.csv", index=False)
    (tdir / "vol_forecast.md").write_text(
        "Test period 2022-2025. QLIKE: lower is better (0 = perfect). RMSE_vol_pp: error of annualized vol in "
        "percentage points. Networks are seed-averaged.\n\n" + tab.round(4).to_markdown(index=False) + "\n")
    (tdir / "vol_forecast_dm.md").write_text(
        "Diebold-Mariano on QLIKE, network vs benchmark. QLIKE_ratio < 1 and DM < 0: the network is better. "
        "p_holm: Holm-corrected over every pair in this table.\n\n" + dm.round(4).to_markdown(index=False) + "\n")
    for h, (tidx, rv, fcs) in figs.items():
        plot(path(cfg, "results_dir", "figures", f"vol_forecast_h{h}.png"), tidx, rv, fcs, h)
    print("\n" + tab[["horizon", "model", "QLIKE", "QLIKE_calm", "QLIKE_stressed", "RMSE_vol_pp",
                      "mean_pred_vol", "mean_true_vol"]].round(3).to_string(index=False))
    print("\n" + dm.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
