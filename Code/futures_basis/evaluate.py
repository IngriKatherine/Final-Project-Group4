"""
Accuracy in USD per barrel (the main model's performance indices) and forecast-comparison tests.

  R2_oos_vs_RW = 1 - MSE / MSE_RW, as in results/chart_ablation; rmse_gain_pct = 100 * (1 - RMSE / RMSE_RW)
  Clark-West (2007): nested models vs the random walk, one-sided (H1: the model is more accurate)
  Diebold-Mariano with the Harvey-Leybourne-Newbold correction: non-nested pairs, two-sided
  Both use Newey-West (Bartlett) variances with h - 1 lags: h-day forecasts from daily origins overlap.
  Holm (1979) adjusts the family of Clark-West tests of the proposed models.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def price_errors(base, true, pred_logret):
    return base * np.exp(pred_logret) - true


def scores(base, true, pred_logret) -> dict:
    """Same definitions as main_model.data.price_metrics."""
    pred = base * np.exp(pred_logret)
    err = pred - true
    move = np.sign(true - base)
    nz = move != 0                                   # zero moves are forward-filled holidays
    rw = true - base
    return {"n": len(true), "rmse_usd": float(np.sqrt(np.mean(err ** 2))), "mae_usd": float(np.mean(np.abs(err))),
            "mape_pct": float(100 * np.mean(np.abs(err) / true)),
            "dir_acc": float(np.mean(np.sign(pred - base)[nz] == move[nz])) if np.any(pred != base) else np.nan,
            "R2_oos_vs_RW": float(1 - np.mean(err ** 2) / np.mean(rw ** 2)),
            "rmse_gain_pct": float(100 * (1 - np.sqrt(np.mean(err ** 2) / np.mean(rw ** 2))))}


def _nw_var(d: np.ndarray, h: int) -> float:
    """Long-run variance of the mean of d: Newey-West, Bartlett weights, h - 1 lags."""
    n, dc = len(d), d - d.mean()
    gamma = [dc[k:] @ dc[: n - k] / n for k in range(h)]
    return (gamma[0] + 2 * sum((1 - k / h) * gamma[k] for k in range(1, h))) / n


def clark_west(true, pred_small, pred_large, h: int) -> dict:
    """Positive statistic favours the larger model. Prices in, so pred_small = base for the random walk."""
    f = (true - pred_small) ** 2 - ((true - pred_large) ** 2 - (pred_small - pred_large) ** 2)
    v = _nw_var(f, h)
    if v <= 0:
        return {"CW": np.nan, "CW_p_value": np.nan}
    s = f.mean() / np.sqrt(v)
    return {"CW": float(s), "CW_p_value": float(stats.norm.sf(s))}


def diebold_mariano(true, pred_1, pred_2, h: int) -> dict:
    """Negative statistic: model 1 is more accurate (squared error)."""
    d = (true - pred_1) ** 2 - (true - pred_2) ** 2
    n, v = len(d), _nw_var(d, h)
    if v <= 0:
        return {"DM": np.nan, "DM_p_value": np.nan}
    s = d.mean() / np.sqrt(v) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"DM": float(s), "DM_p_value": float(2 * stats.t.sf(abs(s), df=n - 1))}


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1.0)
    return out
