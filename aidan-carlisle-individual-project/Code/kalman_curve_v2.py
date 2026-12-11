"""
Respecified Kalman model of the WTI futures curve (follows curve_eda.py; the original is kalman_curve.py).

What the EDA found, and the change it motivates
  1. Two speeds of mean reversion. The front spread CL1-CL2 halves in ~4 weeks, but the two-factor fit
     has kappa 0.81 (half-life ~45 weeks)     -> a THIRD factor: fast spread chi_f + slow chi_s + equilibrium xi.
  2. Volatility is not constant (front vol 2.6x higher when OVX is high; z^2 autocorrelation 0.42; RMS z by
     year 0.44 .. 1.62)                        -> factor variances scaled by LAGGED realised volatility:
         Q_t = D_t W D_t,  D_t = diag(r_t^beta_c, r_t^beta_c, r_t^beta_x),
         r_t = (20-day realised vol of the front contract at the end of week t-1) / (its median in the fit window).
     r_t is known when week t starts, so this is still an exact linear Gaussian Kalman filter.
     (The pricing term A(tau) uses the unscaled covariance: the variance level shifts the convexity term by
     well under a basis point at these maturities.)
  3. Stale 2018-19 Yahoo deferred quotes (lag-1 autocorr -0.43 / -0.19), different noise at the short and the
     long end                                  -> measurement-error sd: s_short (tau < 1 y), s_long (tau >= 1 y),
                                                 and s_long x m_early for deferred quotes in 2018-2019.

Model (Schwartz-Smith with N = 2 or 3 factors; physical drift: chi -> 0, xi drifts at mu)
    log S = sum_i x_i,   d chi_i = -kappa_i chi_i dt + dZ_i,   d xi = mu dt + dZ_xi,   Cov(dZ) = Sigma dt
    log F(t, tau) = sum_i exp(-kappa_i tau) x_i + A(tau) + e,   kappa_xi = 0
    A(tau) = mu* tau - sum_{chi_i} lambda_i g(kappa_i, tau) + 0.5 sum_ij Sigma_ij g(kappa_i + kappa_j, tau),
    g(a, tau) = (1 - exp(-a tau)) / a  (= tau when a = 0)
  Sigma is parametrised by its Cholesky factor (always positive definite); kappa_f = kappa_s + exp(.) keeps the
  fast factor fast.

Specifications compared (all fitted on 2018-01 .. 2024-04, the weeks with both ends of the curve, then filtered
2000-2026 with the parameters fixed: 2000-2017 and 2024-04 .. 2026 are out of the fit window)
  M2       two factors, one measurement error                 (the original model, refitted here)
  M2e      two factors, short / long / early-deferred errors
  M3e      three factors, same errors
  M2v      M2e + volatility scaling
  M3v      M3e + volatility scaling

Outputs (Code/results/curve/v2/): comparison.md, params_<spec>.csv, factors_weekly_<spec>.csv,
                                  rmsz_by_year.png, factors_<best>.png

Usage (from Code/):
    python -m input_models.curve.kalman_curve_v2
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit
from scipy import optimize, stats

from input_models.curve import kalman_curve as kc
from project import load_config, path

DT = kc.DT
FIT_START, FIT_END = kc.FIT_START, kc.FIT_END
EARLY_END = "2019-12-31"                      # stale deferred quotes before this
RV_WINDOW = 20
SPECS = {                                      # n factors, separate errors, volatility scaling
    "M2": (2, False, False),
    "M2e": (2, True, False),
    "M3e": (3, True, False),
    "M2v": (2, True, True),
    "M3v": (3, True, True),
}


def out(cfg, name):
    f = path(cfg, "results_dir", "curve", "v2", name)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


# ----------------------------------------------------------------------------------------------
# Filter (numba)
# ----------------------------------------------------------------------------------------------
@njit(cache=True)
def _g(a, tau):
    return tau if a < 1e-10 else (1.0 - np.exp(-a * tau)) / a


@njit(cache=True)
def _A(tau, kap, Sig, lam, mustar):
    n = kap.shape[0]
    a = mustar * tau
    for i in range(n - 1):
        a -= lam[i] * _g(kap[i], tau)
    for i in range(n):
        for j in range(n):
            a += 0.5 * Sig[i, j] * _g(kap[i] + kap[j], tau)
    return a


@njit(cache=True)
def _filter(Y, TAU, S, scale, kap, Sig, lam, mu, mustar, x0, P0, store):
    T, M = Y.shape
    n = kap.shape[0]
    G = np.exp(-kap * DT)
    c = np.zeros(n)
    c[n - 1] = mu * DT
    W = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            W[i, j] = Sig[i, j] * _g(kap[i] + kap[j], DT)
    x, P = x0.copy(), P0.copy()
    ll = 0.0
    xs = np.full((T, n), np.nan)
    Ps = np.full((T, n, n), np.nan)
    Z = np.full((T, M), np.nan)                          # standardised innovations
    for t in range(T):
        x = c + G * x
        Q = W * np.outer(scale[t], scale[t])
        P = np.outer(G, G) * P + Q
        idx = np.where(np.isfinite(Y[t]))[0]
        m = idx.shape[0]
        if m > 0:
            H = np.empty((m, n))
            v = np.empty(m)
            R = np.zeros((m, m))
            for k in range(m):
                ta = TAU[t, idx[k]]
                for i in range(n):
                    H[k, i] = np.exp(-kap[i] * ta)
                v[k] = Y[t, idx[k]] - (H[k] @ x + _A(ta, kap, Sig, lam, mustar))
                R[k, k] = S[t, idx[k]] ** 2
            PHt = P @ H.T
            F = H @ PHt + R
            F = 0.5 * (F + F.T)
            ok = True
            for k in range(m):
                if not F[k, k] > 0:
                    ok = False
            if not ok:
                return -1e12, xs, Ps, Z
            L = np.linalg.cholesky(F)
            a = np.linalg.solve(L, v)
            ll += -0.5 * (m * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + a @ a)
            Finv = np.linalg.inv(F)
            K = PHt @ Finv
            x = x + K @ v
            P = P - K @ H @ P
            P = 0.5 * (P + P.T)
            if store:
                for k in range(m):
                    Z[t, idx[k]] = v[k] / np.sqrt(F[k, k])
        if store:
            xs[t] = x
            Ps[t] = P
    return ll, xs, Ps, Z


# ----------------------------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------------------------
def n_params(n, sep, vol):
    return (n - 1) + n * (n + 1) // 2 + (n - 1) + 2 + (3 if sep else 1) + (2 if vol else 0)


def unpack(th, n, sep, vol):
    th = np.asarray(th, float)
    i = 0
    if n == 3:
        ks = np.exp(th[0]); kf = ks + np.exp(th[1]); i = 2
        kap = np.array([kf, ks, 0.0])
    else:
        kap = np.array([np.exp(th[0]), 0.0]); i = 1
    L = np.zeros((n, n))
    for r in range(n):
        for c in range(r + 1):
            L[r, c] = np.exp(th[i]) if r == c else th[i]
            i += 1
    Sig = L @ L.T
    lam = th[i:i + n - 1]; i += n - 1
    mu, mustar = th[i], th[i + 1]; i += 2
    if sep:
        s_short, s_long, early = np.exp(th[i]), np.exp(th[i + 1]), 1.0 + np.exp(th[i + 2]); i += 3
    else:
        s_short = s_long = np.exp(th[i]); early = 1.0; i += 1
    bc, bx = (th[i], th[i + 1]) if vol else (0.0, 0.0)
    return dict(kap=kap, Sig=Sig, lam=np.asarray(lam, float), mu=mu, mustar=mustar, s_short=s_short,
                s_long=s_long, early=early, beta_c=bc, beta_x=bx, n=n)


def start_values(n, sep, vol, variant=0):
    rng = np.random.default_rng(variant)
    if n == 3:
        th = [np.log(0.6), np.log(8.0), np.log(0.35), 0.0, np.log(0.3), 0.02, 0.02, np.log(0.12)]
        lam = [0.0, 0.03]
    else:
        th = [np.log(0.8), np.log(0.37), 0.05, np.log(0.11)]
        lam = [0.03]
    th += lam + [0.0, -0.03]
    th += [np.log(0.012), np.log(0.02), np.log(1.0)] if sep else [np.log(0.0165)]
    th += [0.8, 0.5] if vol else []
    th = np.array(th)
    if variant:
        th = th + rng.normal(0, 0.3, len(th))
    return th


def bounds(n, sep, vol):
    b = [(np.log(0.01), np.log(5.0))] + ([(np.log(0.5), np.log(52.0))] if n == 3 else [])
    for r in range(n):
        for c in range(r + 1):
            b.append((np.log(0.01), np.log(3.0)) if r == c else (-3.0, 3.0))
    b += [(-2.0, 2.0)] * (n - 1) + [(-1.0, 1.0), (-1.0, 1.0)]
    b += [(np.log(1e-4), np.log(0.2))] * 2 + [(np.log(1e-3), np.log(20.0))] if sep else [(np.log(1e-4), np.log(0.2))]
    b += [(-1.0, 3.0), (-1.0, 3.0)] if vol else []
    return b


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def front_realised_vol(cfg) -> pd.Series:
    """Daily 20-day realised vol (annualised) of the front contract, roll-adjusted (no roll jumps)."""
    f = out(cfg, "front_daily_returns.csv")
    if f.exists():
        r = pd.read_csv(f, index_col=0, parse_dates=True)["ret"]
    else:
        from input_models.curve import curve_eda
        d = curve_eda.daily_returns(cfg)
        r = d[d.contract == "N1"].set_index("date")["ret"].sort_index()
        r.to_frame("ret").to_csv(f)
    return np.sqrt(252) * r.rolling(RV_WINDOW, min_periods=15).std()


def panel(cfg, exclude: tuple = ()):
    logF, tau = kc.curve_panel(cfg, exclude)
    rv = front_realised_vol(cfg)
    rv_w = kc.weekly_on(rv, logF.index, lag_weeks=1)          # value at the end of the previous week
    fitm = (logF.index >= FIT_START) & (logF.index <= FIT_END)
    ratio = (rv_w / rv_w[fitm].median()).fillna(1.0).clip(0.2, 8.0)
    deferred = np.array([c not in ("CL1", "CL2", "CL3", "CL4") for c in logF.columns])
    early_rows = logF.index <= EARLY_END
    return logF, tau, ratio, deferred, early_rows, fitm


def meas_sd(p, tau, deferred, early_rows):
    S = np.where(tau < 1.0, p["s_short"], p["s_long"])
    S = np.where(deferred[None, :] & early_rows[:, None], S * p["early"], S)
    return np.where(np.isfinite(tau), S, 1.0)


def scale_matrix(p, ratio):
    r = ratio.to_numpy()
    n = p["n"]
    sc = np.empty((len(r), n))
    sc[:, :n - 1] = (r ** p["beta_c"])[:, None]
    sc[:, n - 1] = r ** p["beta_x"]
    return sc


def run(p, Y, TAU, deferred, early_rows, ratio, store=False):
    n = p["n"]
    x0 = np.zeros(n); x0[-1] = np.nanmean(Y[0])
    P0 = np.eye(n) * 0.1
    S = meas_sd(p, TAU, deferred, early_rows)
    TAUc = np.where(np.isfinite(TAU), TAU, 0.0)
    return _filter(Y, TAUc, S, scale_matrix(p, ratio), p["kap"], p["Sig"], p["lam"], p["mu"], p["mustar"],
                   x0, P0, store)


def fit(spec, logF, tau, ratio, deferred, early_rows, fitm, starts=6):
    n, sep, vol = SPECS[spec]
    Y, T_ = logF[fitm].to_numpy(), tau[fitm].to_numpy()
    rr, dr, er = ratio[fitm], deferred, early_rows[fitm]
    b = bounds(n, sep, vol)

    def nll(th):
        ll = run(unpack(th, n, sep, vol), Y, T_, dr, er, rr)[0]
        return 1e12 if not np.isfinite(ll) else -ll

    best = None
    for v in range(starts):
        th0 = np.clip(start_values(n, sep, vol, v), [lo for lo, _ in b], [hi for _, hi in b])
        r = optimize.minimize(nll, th0, method="Nelder-Mead",
                              options={"maxiter": 20000, "maxfev": 20000, "xatol": 1e-7, "fatol": 1e-6, "adaptive": True})
        r = optimize.minimize(nll, np.clip(r.x, [lo for lo, _ in b], [hi for _, hi in b]), method="L-BFGS-B", bounds=b)
        if best is None or r.fun < best.fun:
            best = r
    p = unpack(best.x, n, sep, vol)
    return p, -best.fun, best.x


def describe(p, ll, k, n_obs):
    n = p["n"]
    sd = np.sqrt(np.diag(p["Sig"]))
    corr = p["Sig"] / np.outer(sd, sd)
    names = ["chi_f", "chi_s", "xi"] if n == 3 else ["chi", "xi"]
    d = {}
    for i, nm in enumerate(names[:-1]):
        d[f"kappa_{nm}"] = p["kap"][i]
        d[f"half_life_weeks_{nm}"] = np.log(2) / p["kap"][i] * 52
    for i, nm in enumerate(names):
        d[f"sigma_{nm}"] = sd[i]
    for i in range(n):
        for j in range(i + 1, n):
            d[f"rho_{names[i]}_{names[j]}"] = corr[i, j]
    for i, nm in enumerate(names[:-1]):
        d[f"lambda_{nm}"] = p["lam"][i]
    d.update(mu=p["mu"], mu_star=p["mustar"], s_short=p["s_short"], s_long=p["s_long"], early_multiplier=p["early"],
             beta_chi=p["beta_c"], beta_xi=p["beta_x"], loglik=ll, n_params=k,
             BIC=-2 * ll + k * np.log(n_obs), AIC=-2 * ll + 2 * k)
    return d


def implied_vol(p, tau, ms_c=1.0, ms_x=1.0):
    """Model vol of log F at maturity tau; ms_* = mean of the squared variance multipliers."""
    n = p["n"]
    e = np.array([np.exp(-k * tau) for k in p["kap"]])
    m = np.array([ms_c] * (n - 1) + [ms_x])
    S = p["Sig"] * np.sqrt(np.outer(m, m))
    return np.sqrt(e @ S @ e)


# ----------------------------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------------------------
def diagnostics(spec, p, logF, tau, ratio, deferred, early_rows, fitm):
    Y, T_ = logF.to_numpy(), tau.to_numpy()
    _, xs, Ps, Z = run(p, Y, T_, deferred, early_rows, ratio, store=True)
    z = pd.DataFrame(Z, index=logF.index, columns=logF.columns).stack().rename("z").reset_index()
    z.columns = ["week", "contract", "z"]
    tt = pd.DataFrame(T_, index=logF.index, columns=logF.columns).stack().rename("tau").reset_index()
    tt.columns = ["week", "contract", "tau"]
    z = z.merge(tt, on=["week", "contract"])
    z["bucket"] = pd.cut(z.tau, [-1e-9, 1 / 12, 4 / 12, 2, 10], labels=["front", "1-4m", "1-2y", "2y+"])
    rows = {}
    for b, g in z.groupby("bucket", observed=True):
        w = g.groupby("week")["z"].mean()
        rows[b] = {"sd": g.z.std(), "excess kurt": stats.kurtosis(g.z),
                   "ac z^2": w.pow(2).autocorr(), "ac z": w.autocorr()}
    by_year = z.assign(year=z.week.dt.year).groupby("year").z.apply(lambda s: np.sqrt(np.mean(s ** 2)))
    infit = z.week.between(pd.Timestamp(FIT_START), pd.Timestamp(FIT_END))
    pre = z.week < pd.Timestamp(FIT_START)
    post = z.week > pd.Timestamp(FIT_END)
    ly = np.log(by_year)
    summ = {"spec": spec,
            "log-RMS-z spread across years (sd)": ly.std(),
            "RMS z 2013 (calm)": by_year.get(2013), "RMS z 2008": by_year.get(2008), "RMS z 2020": by_year.get(2020),
            "RMS z 2025": by_year.get(2025), "RMS z 2026": by_year.get(2026),
            "RMS z in fit window": np.sqrt(np.mean(z[infit].z ** 2)),
            "RMS z 2000-2017 (out of window)": np.sqrt(np.mean(z[pre].z ** 2)),
            "RMS z 2024-04..2026 (out of window)": np.sqrt(np.mean(z[post].z ** 2)),
            "front: ac z^2": rows["front"]["ac z^2"], "1-4m: ac z^2": rows["1-4m"]["ac z^2"],
            "front: excess kurt": rows["front"]["excess kurt"], "1-4m: excess kurt": rows["1-4m"]["excess kurt"]}
    # pricing errors with the filtered state
    n = p["n"]
    errs = []
    for t in range(len(Y)):
        o = np.isfinite(Y[t])
        if not o.any():
            continue
        for ta, y in zip(T_[t, o], Y[t, o]):
            fitv = sum(np.exp(-p["kap"][i] * ta) * xs[t, i] for i in range(n)) + _A(ta, p["kap"], p["Sig"], p["lam"], p["mustar"])
            errs.append((ta, y - fitv))
    e = pd.DataFrame(errs, columns=["tau", "err"])
    e["bucket"] = pd.cut(e.tau, [-1e-9, 0.25, 1, 3, 10], labels=["< 3 m", "3-12 m", "1-3 y", "3-10 y"])
    rmse = e.groupby("bucket", observed=True).err.agg(lambda v: 100 * np.sqrt(np.mean(v ** 2)))
    for b, v in rmse.items():
        summ[f"pricing RMSE % {b}"] = v
    # unconditional implied vol vs EDA (2018-24 empirical: 0-1m 0.548, 3-4m 0.401, ~3.3y 0.135)
    sc = scale_matrix(p, ratio)[fitm]
    msc, msx = np.mean(sc[:, 0] ** 2), np.mean(sc[:, -1] ** 2)
    for lbl, ta in (("vol 0-1m (emp 0.548)", 0.041), ("vol 3-4m (emp 0.401)", 0.287), ("vol 3.3y (emp 0.135)", 3.255)):
        summ[lbl] = implied_vol(p, ta, msc, msx)
    names = ["chi_f", "chi_s", "xi"] if n == 3 else ["chi", "xi"]
    fac = pd.DataFrame(xs, index=logF.index, columns=names)
    for i, nm in enumerate(names):
        fac[f"sd_{nm}"] = np.sqrt(Ps[:, i, i])
    fac["chi"] = fac[names[:-1]].sum(axis=1) if n == 3 else fac["chi"]
    fac["logS"] = fac[names].sum(axis=1)
    fac["spread12"] = logF["CL1"] - logF["CL2"]
    fac["vol_ratio"] = ratio
    fac.index.name = "week"
    return summ, by_year, fac


def main():
    cfg = load_config()
    logF, tau, ratio, deferred, early_rows, fitm = panel(cfg)
    n_obs = int(np.isfinite(logF[fitm].to_numpy()).sum())
    print(f"panel {len(logF)} weeks; fit window {fitm.sum()} weeks, {n_obs} observations; "
          f"vol ratio range {ratio.min():.2f} .. {ratio.max():.2f}", flush=True)
    params, summaries, years, facs = {}, [], {}, {}
    for spec, (n, sep, vol) in SPECS.items():
        p, ll, th = fit(spec, logF, tau, ratio, deferred, early_rows, fitm)
        k = n_params(n, sep, vol)
        params[spec] = describe(p, ll, k, n_obs)
        pd.Series(params[spec]).to_csv(out(cfg, f"params_{spec}.csv"), header=["value"])
        np.save(out(cfg, f"theta_{spec}.npy"), th)
        s, y, fac = diagnostics(spec, p, logF, tau, ratio, deferred, early_rows, fitm)
        summaries.append(s); years[spec] = y; facs[spec] = fac
        fac.to_csv(out(cfg, f"factors_weekly_{spec}.csv"))
        print(spec, {k_: round(v, 4) for k_, v in params[spec].items()}, flush=True)

    P = pd.DataFrame(params)
    D = pd.DataFrame(summaries).set_index("spec").T
    Yr = pd.DataFrame(years)
    # likelihood-ratio tests of the nested steps
    lr = []
    for a, b_ in (("M2", "M2e"), ("M2e", "M3e"), ("M2e", "M2v"), ("M3e", "M3v"), ("M2v", "M3v")):
        stat = 2 * (P.at["loglik", b_] - P.at["loglik", a])
        df = P.at["n_params", b_] - P.at["n_params", a]
        lr.append({"restricted": a, "general": b_, "LR": stat, "df": int(df), "p": stats.chi2.sf(stat, df)})
    lr = pd.DataFrame(lr)
    best = min(SPECS, key=lambda s_: P.at["BIC", s_])

    # validation of the best spec's factors against inventories / positioning
    corr, ep = kc.validation(cfg, facs[best])
    extra = []
    if SPECS[best][0] == 3:
        inv = pd.read_csv(path(cfg, "processed_dir").parent / "EIA" / "inventories.csv", index_col=0, parse_dates=True)
        dev = lambda s: 100 * (np.log(s) - np.log(s).rolling(52, min_periods=40).mean())
        for nm, s in (("Cushing", inv["CUSHING_STOCKS"].dropna()), ("US crude", inv["US_CRUDE_STOCKS"].dropna())):
            sw = kc.weekly_on(dev(s), facs[best].index)
            for f in ("chi_f", "chi_s"):
                j = pd.concat([facs[best][f], sw], axis=1).dropna()
                extra.append({"variable": f"{nm} stocks, % vs trailing 52w", "factor": f, "corr levels": j.corr().iloc[0, 1],
                              "corr weekly changes": j.diff().corr().iloc[0, 1]})
        j = pd.concat([facs[best]["chi_f"], facs[best]["spread12"]], axis=1).dropna()
        extra.append({"variable": "front spread", "factor": "chi_f", "corr levels": j.corr().iloc[0, 1],
                      "corr weekly changes": j.diff().corr().iloc[0, 1]})

    md = ["# Respecified Kalman model of the WTI curve\n",
          f"Fit window {FIT_START} .. {FIT_END} ({fitm.sum()} weeks, {n_obs} contract observations); filtered "
          "2000-2026 with fixed parameters. Specs: M2 = original two-factor; e = separate short / long / early-deferred "
          "measurement errors; 3 = fast + slow + equilibrium factors; v = factor variances scaled by lagged realised vol.\n",
          "## Parameters\n", P.round(4).to_markdown(), "\n## Nested likelihood-ratio tests (fit window)\n",
          lr.round(4).to_markdown(index=False),
          f"\n## Diagnostics (all weeks 2000-2026 unless stated; well specified: RMS z ~ 1 in every year, ac z^2 ~ 0)\n",
          D.round(3).to_markdown(), "\n## RMS z by year\n", Yr.round(2).to_markdown(),
          f"\n## Best by BIC: {best}. Factor validation\n", corr.round(3).to_markdown(index=False)]
    if extra:
        md += ["\nComponents:\n", pd.DataFrame(extra).round(3).to_markdown(index=False)]
    md += ["\n## Episodes\n", ep.round(3).to_markdown(index=False), ""]
    out(cfg, "comparison.md").write_text("\n".join(md), encoding="utf-8")
    figures(cfg, Yr, facs[best], best)
    print("\n".join(md))


def figures(cfg, Yr, fac, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink2, grid = "#52514e", "#e4e3df"
    cols = {"M2": "#8a8984", "M2e": "#b8b6ae", "M3e": "#2a78d6", "M2v": "#eb6834", "M3v": "#1baf7a"}
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for s_, c in cols.items():
        ax.plot(Yr.index, Yr[s_], marker="o", ms=3, lw=1.2, color=c, label=s_)
    ax.axhline(1, color=ink2, lw=0.6)
    ax.axvspan(2018, 2024.3, color="#e9e7e1", zorder=0)
    ax.set_yscale("log")
    ax.set_ylabel("RMS standardised innovation")
    ax.set_title("Calibration by year (1 = the filter's uncertainty is right; shaded: fit window)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=5)
    ax.grid(color=grid, lw=0.6)
    fig.tight_layout()
    fig.savefig(out(cfg, "rmsz_by_year.png"), dpi=150)
    plt.close(fig)

    three = "chi_f" in fac
    fig, ax = plt.subplots(3 if three else 2, 1, figsize=(11, 8 if three else 6.5), sharex=True)
    ax[0].plot(fac.index, np.exp(fac["logS"]), color="#8a8984", lw=0.8, label="filtered spot")
    ax[0].plot(fac.index, np.exp(fac["xi"]), color="#2a78d6", lw=1.6, label="xi: equilibrium")
    ax[0].set_ylabel("USD / bbl")
    if three:
        ax[1].plot(fac.index, 100 * fac["chi_s"], color="#eb6834", lw=1.2, label="chi_s: slow (cycle)")
        ax[2].plot(fac.index, 100 * fac["chi_f"], color="#a05195", lw=1.0, label="chi_f: fast (front spread / storage)")
    else:
        ax[1].plot(fac.index, 100 * fac["chi"], color="#eb6834", lw=1.2, label="chi")
    for a in ax:
        a.axvspan(pd.Timestamp(FIT_START), pd.Timestamp(FIT_END), color="#e9e7e1", zorder=0)
        a.grid(axis="y", color=grid, lw=0.6)
        a.legend(frameon=False, fontsize=8, loc="upper left")
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
    for a in ax[1:]:
        a.axhline(0, color=ink2, lw=0.6)
        a.set_ylabel("log points x 100")
    ax[0].set_title(f"WTI curve factors, spec {best} (shaded: fit window)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out(cfg, f"factors_{best}.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
