"""Scoring against the random walk (shared metrics from oilfc/metrics.py and oilfc/cra_metrics.py).

* Forecasts are averaged over seeds, converted to prices and scored on price levels (USD/bbl).
* Origins whose base or target price is the interpolated 2020-04-20 print are not scored.
* rel_impr = 1 - RMSE / RMSE_RW (the decision metric); R2_OS = 1 - MSE / MSE_RW.
* CW: Clark-West vs the RW (one-sided, nested); DM: Diebold-Mariano (HLN, Bartlett), two-sided.
  Holm adjustment over EVERY candidate x horizon scored in the period (the whole search).
* Decision (validation only): rel_impr < 0 reject; < 1% insufficient; 1-3% investigate if
  consistent; 3-5% retain and verify; > 5% strong. "Consistent" = better than the RW in a majority
  of the evaluation years.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..cra_metrics import holm, pesaran_timmermann
from ..metrics import clark_west, diebold_mariano


def decision(rel: float, consistent: bool) -> str:
    if rel < 0:
        return "reject"
    if rel < 0.01:
        return "insufficient"
    if rel < 0.03:
        return "investigate" if consistent else "insufficient (inconsistent)"
    if rel < 0.05:
        return "retain"
    return "strong"


def seed_average(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["candidate", "year", "h", "origin", "target_date", "base_price", "true_price"]
    return df.groupby(keys, as_index=False)["pred"].mean()


def _scored(preds: pd.DataFrame, bad: set) -> dict:
    """(candidate, h) -> seed-averaged forecasts on scored origins, as price forecasts indexed by origin."""
    out = {}
    for (cand, h), d in preds.groupby(["candidate", "h"]):
        d = seed_average(d)
        d = d[~d["origin"].isin(bad) & ~d["target_date"].isin(bad)].set_index("origin").sort_index()
        out[cand, h] = d.assign(f=d["base_price"] * np.exp(d["pred"]))
    return out


def score(preds: pd.DataFrame, interp_dates, ref: str | None = None) -> pd.DataFrame:
    """Scores vs the RW; with `ref`, also vs that candidate on common origins (delta_ref = rel - rel_ref,
    DM_ref_p two-sided, years_better_ref)."""
    bad = set(pd.DatetimeIndex(interp_dates))
    sc = _scored(preds, bad) if ref else {}
    rows = []
    for (cand, h), d in preds.groupby(["candidate", "h"]):
        per_seed = d.groupby("seed")
        d = seed_average(d)
        d = d[~d["origin"].isin(bad) & ~d["target_date"].isin(bad)].sort_values("origin")
        y, base = d["true_price"].values, d["base_price"].values
        f = base * np.exp(d["pred"].values)
        e2, e2rw = (y - f) ** 2, (y - base) ** 2
        rmse, rmse_rw = np.sqrt(e2.mean()), np.sqrt(e2rw.mean())
        yr = d.assign(e2=e2, e2rw=e2rw).groupby("year")[["e2", "e2rw"]].mean()
        better = int((yr.e2 < yr.e2rw).sum())
        seed_rel = []
        for _, s in per_seed:
            s = s[~s["origin"].isin(bad) & ~s["target_date"].isin(bad)]
            fs = s["base_price"].values * np.exp(s["pred"].values)
            seed_rel.append(1 - np.sqrt(np.mean((s["true_price"].values - fs) ** 2))
                            / np.sqrt(np.mean((s["true_price"].values - s["base_price"].values) ** 2)))
        cw, dm = clark_west(y, base, f, h=h), diebold_mariano(y, f, base, h=h)
        nonover = np.arange(0, len(y), h)
        pt = pesaran_timmermann((y - base)[nonover], (f - base)[nonover])
        rel = 1 - rmse / rmse_rw
        rows.append({"candidate": cand, "h": h, "n": len(y), "years": len(yr), "RMSE": rmse, "RMSE_RW": rmse_rw,
                     "rel_impr": rel, "seed_rel_min": min(seed_rel), "seed_rel_max": max(seed_rel),
                     "seeds": len(seed_rel), "MAE": np.abs(y - f).mean(), "MAE_RW": np.abs(y - base).mean(),
                     "R2_OS": 1 - e2.sum() / e2rw.sum(), "DirAcc": float(np.mean(np.sign(y - base) == np.sign(f - base))),
                     "PT_p": pt["PT_p_value"], "years_better": better, "CW": cw["CW"], "CW_p": cw["CW_p_value"],
                     "DM": dm["DM"], "DM_p": dm["p_value"]})
        if ref and (ref, h) in sc:
            a, b = sc[cand, h], sc[ref, h]
            c = a.index.intersection(b.index)
            a, b = a.loc[c], b.loc[c]
            e2a, e2b, e2rw = (a.true_price - a.f) ** 2, (b.true_price - b.f) ** 2, (a.true_price - a.base_price) ** 2
            yr = pd.DataFrame({"a": e2a, "b": e2b, "year": a["year"]}).groupby("year").mean()
            rows[-1].update(delta_ref=np.sqrt(e2b.mean() / e2rw.mean()) - np.sqrt(e2a.mean() / e2rw.mean()),
                            years_better_ref=int((yr.a < yr.b).sum()),
                            DM_ref_p=np.nan if cand == ref else
                            diebold_mariano(a.true_price.values, a.f.values, b.f.values, h=h)["p_value"])
    out = pd.DataFrame(rows)
    out["CW_p_holm"] = holm(out["CW_p"].values)
    out["DM_p_holm"] = holm(out["DM_p"].values)
    out["decision"] = [decision(r, b > y / 2) for r, b, y in zip(out.rel_impr, out.years_better, out.years)]
    return out.sort_values(["h", "rel_impr"], ascending=[True, False], ignore_index=True)


def yearly(preds: pd.DataFrame, interp_dates) -> pd.DataFrame:
    """Relative RMSE improvement by year (seed-averaged), for consistency checks."""
    bad = set(pd.DatetimeIndex(interp_dates))
    d = seed_average(preds)
    d = d[~d["origin"].isin(bad) & ~d["target_date"].isin(bad)]
    f = d["base_price"] * np.exp(d["pred"])
    d = d.assign(e2=(d.true_price - f) ** 2, e2rw=(d.true_price - d.base_price) ** 2)
    g = d.groupby(["candidate", "h", "year"])[["e2", "e2rw"]].mean()
    return (1 - np.sqrt(g.e2 / g.e2rw)).rename("rel_impr").reset_index()


def decide_vs_reference(s: pd.DataFrame, seed_s: pd.DataFrame | None = None) -> pd.DataFrame:
    """Phase B rule (EXPERIMENTS.md, fixed before any run), per candidate over the three horizons.
    delta in percentage points of rel_impr. seed_s: the same scores computed per seed (candidate#seed)."""
    rows = []
    for cand, g in s.groupby("candidate"):
        d = g.set_index("h")["delta_ref"] * 100
        seed_min = np.nan
        if seed_s is not None:
            m = seed_s[seed_s.candidate.str.split("#").str[0] == cand].groupby("candidate")["delta_ref"].mean() * 100
            seed_min = m.min() if len(m) > 1 else np.nan
        yrs_ok = int((g["years_better_ref"] > g["years"] / 2).sum())     # more than half the years (6 of 11)
        if (d == 0).all() and g["DM_ref_p"].isna().all():
            dec = "reference"
        elif d.mean() < 0 or d.min() < -0.25:
            dec = "reject"
        elif d.mean() >= 0.10 and d.min() >= -0.10 and yrs_ok >= 2 and not (seed_min < 0):
            dec = "accept"
        else:
            dec = "no gain"
        rows.append({"candidate": cand, **{f"delta_h{h}": v for h, v in d.items()}, "delta_mean": d.mean(),
                     "horizons_6of11_better": yrs_ok, "seed_min_mean_delta": seed_min, "decision_vs_ref": dec})
    return pd.DataFrame(rows).sort_values("delta_mean", ascending=False, ignore_index=True)
