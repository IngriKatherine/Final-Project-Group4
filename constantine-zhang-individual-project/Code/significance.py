"""
Forecast comparison tests, on prices in USD per barrel.

Carried over from the earlier pipeline (oilfc/metrics.py and oilfc/cra_metrics.py):
  * diebold_mariano  equal accuracy of two forecasts; Harvey-Leybourne-Newbold correction and a
                     Newey-West variance with Bartlett weights and h-1 lags (h-step errors overlap).
                     Negative statistic = the first forecast is more accurate.
  * clark_west       the same question when one model nests the other (the random walk is nested in
                     every model; the model without the chart is nested in the model with it). DM is
                     biased against the larger model there. Positive statistic favours the larger model.
  * pesaran_timmermann  directional skill vs independence; use non-overlapping origins for h > 1.
  * holm             Holm-Bonferroni adjusted p-values.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _newey_west_var(d: np.ndarray, h: int) -> float:
    """Long-run variance of the mean of d with Bartlett weights and h-1 lags."""
    n, d_bar = len(d), d.mean()
    gamma = [np.sum((d[k:] - d_bar) * (d[: n - k] - d_bar)) / n for k in range(h)]
    return (gamma[0] + 2 * sum((1 - k / h) * gamma[k] for k in range(1, h))) / n


def diebold_mariano(y, f1, f2, h: int = 1) -> dict:
    y, f1, f2 = map(np.asarray, (y, f1, f2))
    d = (y - f1) ** 2 - (y - f2) ** 2
    n, var = len(d), _newey_west_var(d, h)
    if var <= 0:
        return {"DM": np.nan, "p_value": np.nan}
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = hln * d.mean() / np.sqrt(var)
    return {"DM": float(stat), "p_value": float(2 * stats.t.sf(abs(stat), df=n - 1))}


def clark_west(y, f_small, f_large, h: int = 1) -> dict:
    y, fs, fl = map(np.asarray, (y, f_small, f_large))
    f = (y - fs) ** 2 - ((y - fl) ** 2 - (fs - fl) ** 2)
    var = _newey_west_var(f, h)
    if var <= 0:
        return {"CW": np.nan, "CW_p_value": np.nan}
    stat = f.mean() / np.sqrt(var)
    return {"CW": float(stat), "CW_p_value": float(stats.norm.sf(stat))}


def pesaran_timmermann(actual_move, forecast_move) -> dict:
    """One-sided test of directional skill. NaN when either series never changes sign."""
    x, y = np.asarray(actual_move) > 0, np.asarray(forecast_move) > 0
    n = len(x)
    px, py, p_hat = x.mean(), y.mean(), np.mean(x == y)
    p_star = py * px + (1 - py) * (1 - px)
    v_hat = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
              + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    if v_hat - v_star <= 0:
        return {"PT": np.nan, "PT_p_value": np.nan, "hit_rate": float(p_hat), "n": n}
    s = (p_hat - p_star) / np.sqrt(v_hat - v_star)
    return {"PT": float(s), "PT_p_value": float(stats.norm.sf(s)), "hit_rate": float(p_hat), "n": n}


def holm(p_values) -> np.ndarray:
    p = np.asarray(p_values, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - k) * p[i]))
        out[i] = running
    return out
