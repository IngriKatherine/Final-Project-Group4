"""
Rolling refits of K3v (three-factor curve model, realised-vol scaling, two variance regimes; kim_curve.py)
for walk-forward evaluation (main_model/rolling_select.py), so its filtered states can be used out of sample.

For each forecast period the parameters are estimated on 2000-01 .. the period's train_end (Y-2 for
rolling year Y; config's train_end for the main split), the same rows every candidate trains on. The
filter then runs over 2000-2026 with those parameters fixed. Filtered states are causal (each week uses
only prices up to that week), so the states after train_end are genuinely out of sample.

Choices fixed before running
  window       expanding, from 2000-01-01. The long end (deferred contracts) only exists from 2018, so
               the fits for 2019 and 2020 (train_end 2017 / 2018) see contracts 1-4 only: the slow factor
               and the random walk are weakly separated there. Reported, not fixed.
  starts       no information from after train_end: a neutral hand-set start, the previous period's fit
               (if any) and two random perturbations of the neutral start. Nelder-Mead then L-BFGS-B, as
               in kim_curve.fit_spec.
  vol ratio    the realised-vol scale is normalised by its median over the fit window.
  maturities   the filter only uses contracts with maturities inside the range the fit window contained
               (tau <= 1.1 x the longest tau fitted). Before 2018 that is contracts 1-4: a model fitted
               on them alone has no business pricing 6-year contracts, and when it was made to, its fast
               and slow factors ran to +-5 sd in offsetting directions (found in a data check, before any
               forecast was scored).

Outputs (Code/results/curve/rolling/): theta_K3v_fit<E>.npy, states_K3v_fit<E>.csv, fits.csv

Usage (from Code/):
    python -m input_models.curve.kim_rolling --fit-end 2017        # one fit (they run in parallel)
    python -m input_models.curve.kim_rolling --summary
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import optimize

from input_models.curve import kalman_curve as kc
from input_models.curve import kalman_curve_v2 as v2
from input_models.curve import kim_curve as km
from project import load_config, path

SPEC = "K3v"
FIT_START = "2000-01-01"
FIT_ENDS = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]  # rolling years 2019-2025 -> Y-2 (main's rolling_select); 2024 also the main split


def out(cfg, name):
    f = path(cfg, "results_dir", "curve", "rolling", name)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def panel(cfg, fit_end: int):
    logF, tau = kc.curve_panel(cfg)
    rv_w = kc.weekly_on(v2.front_realised_vol(cfg), logF.index, lag_weeks=1)
    fitm = (logF.index >= FIT_START) & (logF.index <= f"{fit_end}-12-31")
    med = float(rv_w[fitm].median())
    ratio = (rv_w / med).fillna(1.0).clip(0.2, 8.0)
    return logF, tau, ratio, fitm, med


def neutral_start(nb=3, reg=True):
    th = [np.log(0.5), np.log(8.0)]                                  # kappa_s, kappa_f - kappa_s
    for r in range(3):
        for c in range(r + 1):
            th.append(np.log(0.3) if r == c else 0.0)
    th += [0.0, 0.0, 0.0, 0.0, np.log(0.005), np.log(0.01)]           # lambdas, mu, mu*, s_short, s_long
    th += [1.0, 0.5, 0.5][:nb]
    th += [np.log(3.0), np.log(0.97 / 0.03), np.log(0.85 / 0.15)] if reg else []
    return np.array(th)


def fit(cfg, fit_end: int):
    nb, reg = km.SPECS[SPEC]
    logF, tau, ratio, fitm, med = panel(cfg, fit_end)
    Y, T_, rr = logF[fitm].to_numpy(), tau[fitm].to_numpy(), ratio[fitm].to_numpy()
    b = km.bounds(nb, reg)
    lo, hi = np.array([x for x, _ in b]), np.array([x for _, x in b])

    def nll(th):
        ll = km.run(km.unpack(th, nb, reg), Y, T_, rr)[0]
        return 1e12 if not np.isfinite(ll) else -ll

    th0 = np.clip(neutral_start(nb, reg), lo, hi)
    rng = np.random.default_rng(fit_end)
    starts = [("neutral", th0)]
    prev = [e for e in FIT_ENDS if e < fit_end and out(cfg, f"theta_{SPEC}_fit{e}.npy").exists()]
    if prev:
        starts.append((f"fit{prev[-1]}", np.clip(np.load(out(cfg, f"theta_{SPEC}_fit{prev[-1]}.npy")), lo, hi)))
    while len(starts) < 4:
        starts.append((f"perturbed{len(starts)}", np.clip(th0 + rng.normal(0, 0.25, len(th0)), lo, hi)))
    best, log = None, []
    t0 = time.time()
    for name, st in starts:
        r = optimize.minimize(nll, st, method="Nelder-Mead",
                              options={"maxiter": 15000, "maxfev": 15000, "xatol": 1e-7, "fatol": 1e-6, "adaptive": True})
        r = optimize.minimize(nll, np.clip(r.x, lo, hi), method="L-BFGS-B", bounds=b)
        print(f"fit{fit_end} start {name}: loglik {-r.fun:.2f}  ({time.time() - t0:.0f}s)", flush=True)
        log.append({"start": name, "loglik": float(-r.fun)})
        if best is None or r.fun < best.fun:
            best = r
    np.save(out(cfg, f"theta_{SPEC}_fit{fit_end}.npy"), best.x)
    p = km.unpack(best.x, nb, reg)
    tau_max = states(cfg, fit_end)
    hl = lambda k: np.log(2) / k * 52 if k > 0 else np.inf
    info = {"fit_end": fit_end, "weeks": int(fitm.sum()), "obs": int(np.isfinite(logF[fitm].to_numpy()).sum()),
            "loglik": float(-best.fun), "starts": log, "rv_median": med,
            "kappa_f": float(p["kap"][0]), "kappa_s": float(p["kap"][1]),
            "halflife_f_wk": hl(p["kap"][0]), "halflife_s_wk": hl(p["kap"][1]),
            "beta": p["beta"].tolist(), "h_stress": float(p["h"][1]), "p00": float(p["Ptr"][0, 0]),
            "p11": float(p["Ptr"][1, 1]), "sd": np.sqrt(np.diag(p["Sig"])).tolist(),
            "tau_max_filter": tau_max, "seconds": time.time() - t0}
    with open(out(cfg, f"fit{fit_end}.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return info


def states(cfg, fit_end: int) -> float:
    """Filter 2000-2026 with the fitted parameters, on maturities inside the fitted range; save the states."""
    nb, reg = km.SPECS[SPEC]
    p = km.unpack(np.load(out(cfg, f"theta_{SPEC}_fit{fit_end}.npy")), nb, reg)
    logF, tau, ratio, fitm, _ = panel(cfg, fit_end)
    tau_max = 1.1 * float(np.nanmax(tau[fitm].to_numpy()[np.isfinite(logF[fitm].to_numpy())]))
    Y = logF.to_numpy().copy()
    Y[~(tau.to_numpy() <= tau_max)] = np.nan
    _, xs, prob, _ = km.run(p, Y, tau.to_numpy(), ratio.to_numpy(), store=True)
    st = pd.DataFrame(xs, index=logF.index, columns=["chi_f", "chi_s", "xi"])
    st["p_stress"] = prob[:, 1]
    st["vol_ratio"] = ratio
    st.index.name = "week"
    st.to_csv(out(cfg, f"states_{SPEC}_fit{fit_end}.csv"))
    f = out(cfg, f"fit{fit_end}.json")
    if f.exists():
        info = json.load(open(f))
        info["tau_max_filter"] = tau_max
        json.dump(info, open(f, "w"), indent=1)
    return tau_max


def summary(cfg):
    rows = []
    for e in FIT_ENDS:
        f = out(cfg, f"fit{e}.json")
        if f.exists():
            d = json.load(open(f))
            rows.append({"fit_end": e, "weeks": d["weeks"], "loglik": round(d["loglik"], 1),
                         "best minus worst start": round(max(s["loglik"] for s in d["starts"])
                                                         - min(s["loglik"] for s in d["starts"]), 1),
                         "hl fast (wk)": round(d["halflife_f_wk"], 1), "hl slow (wk)": round(d["halflife_s_wk"], 1),
                         "beta f/s/xi": "/".join(f"{x:.2f}" for x in d["beta"]),
                         "stress var x": round(d["h_stress"], 1), "p00": round(d["p00"], 3), "p11": round(d["p11"], 3)})
    t = pd.DataFrame(rows)
    t.to_csv(out(cfg, "fits.csv"), index=False)
    print(t.to_string(index=False))
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit-end", type=int)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--states-only", action="store_true", help="refilter with a saved fit")
    args = ap.parse_args()
    cfg = load_config()
    if args.fit_end and args.states_only:
        print(f"fit{args.fit_end}: filter tau_max {states(cfg, args.fit_end):.2f}")
    elif args.fit_end:
        fit(cfg, args.fit_end)
    if args.summary:
        summary(cfg)


if __name__ == "__main__":
    main()
