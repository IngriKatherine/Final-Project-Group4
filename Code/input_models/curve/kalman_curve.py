"""
Latent supply and equilibrium factors of WTI from the futures curve: the Schwartz-Smith (2000)
two-factor model, estimated with a Kalman filter.

    log S(t)     = chi(t) + xi(t)
    d chi        = (-kappa chi - lambda) dt + sigma_chi dZ_chi     short-term deviation, mean-reverting to 0
    d xi         = mu dt + sigma_xi dZ_xi                           long-term equilibrium level (random walk)
    corr(dZ_chi, dZ_xi) = rho

Futures prices are the observations. A contract with time to expiry tau satisfies

    log F(t, tau) = exp(-kappa tau) chi(t) + xi(t) + A(tau) + measurement error,
    A(tau) = mu* tau - (1 - e^{-kappa tau}) lambda / kappa
             + 0.5 [ (1 - e^{-2 kappa tau}) sigma_chi^2 / (2 kappa) + sigma_xi^2 tau
                     + 2 (1 - e^{-kappa tau}) rho sigma_chi sigma_xi / kappa ]

so the short end of the curve loads on chi and the long end on xi. chi is the convenience yield /
supply-tightness factor of the theory of storage: high when inventories are scarce (backwardation),
low in a glut (contango). The Kalman filter extracts chi and xi every week from whatever contracts
are observed that week (the panel is unbalanced).

Data (data_collection/fetch_extra_data.py)
  EIA contracts 1-4 (to 2024-04-05), then Yahoo CL=F as contract 1; Yahoo deferred contracts (2027-2034
  deliveries, from 2018); time to expiry from the NYMEX rule (trading ends 3 business days before the
  25th of the month before delivery; 4 if the 25th is not a business day; US federal holidays).
  Weekly: last observation of each week (Friday). Deferred contracts are dropped once they are among the
  nearest four (they would duplicate contracts 1-4).

Estimation
  Parameters by maximum likelihood on 2018-01 .. 2024-04 (the only years with both the short end, EIA 1-4,
  and the long end, deferred contracts out to ~9 years: the two factors are only separately identified
  with long maturities). The filter then runs over 2000-2026 with the parameters fixed. Before 2018 only
  maturities up to ~4 months are observed, so xi is less precise there (its filter variance is reported).
  This is an interpretive model: the parameters use data up to 2024, so the factors are NOT inputs for a
  forecast evaluated before 2024.

Validation (does chi mean what the theory says?)
  chi vs Cushing and US crude inventories (deviation from the trailing 52-week mean), CFTC managed-money
  positioning, the front spread; chi and xi in dated episodes (2008, 2014-16, April 2020, 2022).

Outputs (Code/results/curve/)
  factors_weekly.csv, params.csv, validation.md, figures: factors.png, chi_vs_cushing.png

Usage (from Code/):
    python -m input_models.curve.kalman_curve
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy import optimize

from project import load_config, path

MONTH_CODES = "FGHJKMNQUVXZ"
DT = 1 / 52
FIT_START, FIT_END = "2018-01-01", "2024-04-05"
DEFERRED_TARGETS = (1.5, 3.0, 6.0)   # years: at most one deferred contract nearest each, per week. A balanced
                                     # cross-section; with all ~26 deferred contracts the likelihood is dominated by
                                     # the long end and the optimiser abandons the short end (kappa -> 0, rho -> -1).
BDAY = pd.offsets.CustomBusinessDay(holidays=USFederalHolidayCalendar().holidays("1980-01-01", "2040-12-31"))
EPISODES = {
    "2008 H1 spike (tight market)": ("2008-03-01", "2008-07-15"),
    "2008 H2 crash": ("2008-09-15", "2009-02-28"),
    "2014-16 shale glut": ("2015-01-01", "2016-02-29"),
    "2018 Q4 sell-off": ("2018-10-15", "2018-12-31"),
    "April 2020 storage crisis": ("2020-03-15", "2020-05-15"),
    "2022 Ukraine war (tight)": ("2022-03-01", "2022-07-31"),
    "2026 Strait of Hormuz": ("2026-01-01", "2026-11-30"),
}


def out(cfg, *parts):
    f = path(cfg, "results_dir", "curve", *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


# ----------------------------------------------------------------------------------------------
# Contract calendar
# ----------------------------------------------------------------------------------------------
def last_trade(year: int, month: int) -> pd.Timestamp:
    """NYMEX CL: 3 business days before the 25th of the month before delivery (4 if the 25th is a holiday/weekend)."""
    prev = pd.Timestamp(year, month, 1) - pd.Timedelta(days=1)
    d25 = pd.Timestamp(prev.year, prev.month, 25)
    base = d25 if BDAY.is_on_offset(d25) else d25 - BDAY
    return base - 3 * BDAY


def nearby_expiries(t: pd.Timestamp, n: int = 4) -> list[pd.Timestamp]:
    out, y, m = [], t.year, t.month
    while len(out) < n:
        e = last_trade(y, m)
        if e >= t:
            out.append(e)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def barchart_contracts(data_dir) -> pd.DataFrame:
    """Daily settlements of individual expired contracts (Data/BARCHART/<SYM>.csv, columns Time, Latest), one column
    per contract named BC_<SYM>. They fill CL2-CL4 after EIA's series ends (2024-04-05)."""
    cols = {}
    for f in sorted((data_dir / "BARCHART").glob("CL???.csv")):
        d = pd.read_csv(f, usecols=["Time", "Latest"])
        d.index = pd.to_datetime(d.pop("Time"), errors="coerce")        # the site's own CSVs end in a footer line
        cols[f"BC_{f.stem}"] = d["Latest"][d.index.notna()].sort_index()
    return pd.DataFrame(cols)


def curve_panel(cfg, exclude: tuple = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weekly log prices and times to expiry (years) of every observed contract: (logF, tau), same shape.
    exclude: Barchart contract symbols (e.g. "CLZ25") to leave out, for out-of-sample pricing checks."""
    data_dir = path(cfg, "processed_dir").parent
    eia = pd.read_csv(data_dir / "EIA" / "futures_curve.csv", index_col=0, parse_dates=True)
    front = pd.read_csv(path(cfg, "yahoo_dir", "ohlcv_WTI.csv"), index_col=0, parse_dates=True)["Close"]
    deferred = pd.read_csv(path(cfg, "yahoo_dir", "cl_deferred.csv"), index_col=0, parse_dates=True)
    bc = barchart_contracts(data_dir).drop(columns=[f"BC_{s}" for s in exclude], errors="ignore")
    bc_exp = {last_trade(2000 + int(c[-2:]), MONTH_CODES.index(c[-3]) + 1): c for c in bc.columns}
    eia_end = eia.index.max()
    near = eia.copy()
    after = front[front.index > eia_end]
    near = pd.concat([near, after.rename("CL1").to_frame()])
    daily = near.join(deferred, how="outer").join(bc, how="outer").sort_index()
    daily = daily[daily.index >= "2000-01-01"]
    daily = daily.where(daily > 0)                                       # April 2020 front month -> missing
    weekly = daily.groupby(daily.index.to_period("W-FRI")).tail(1)      # last trading day of each week
    logF, tau = pd.DataFrame(np.nan, weekly.index, weekly.columns), pd.DataFrame(np.nan, weekly.index, weekly.columns)
    for t in weekly.index:
        exps = nearby_expiries(t, 4)
        for k in range(4):
            c = f"CL{k + 1}"
            v = weekly.at[t, c] if c in weekly else np.nan
            if not np.isfinite(v) and k > 0 and t > eia_end and exps[k] in bc_exp:
                v = weekly.at[t, bc_exp[exps[k]]]
            if np.isfinite(v):
                logF.at[t, c], tau.at[t, c] = np.log(v), max((exps[k] - t).days, 0) / 365.25
        avail = {}
        for c in deferred.columns:
            v = weekly.at[t, c] if c in weekly else np.nan
            if np.isfinite(v):
                e = last_trade(2000 + int(c[-2:]), MONTH_CODES.index(c[2]) + 1)
                if e > exps[-1]:                                         # not one of the nearest four
                    avail[c] = (np.log(v), (e - t).days / 365.25)
        chosen = {min(avail, key=lambda c: abs(avail[c][1] - target)) for target in DEFERRED_TARGETS} if avail else set()
        for c in chosen:
            logF.at[t, c], tau.at[t, c] = avail[c]
    keep = [c for c in logF.columns if not c.startswith("BC_")]
    return logF[keep], tau[keep]


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------
NAMES = ["kappa", "sigma_chi", "lambda", "mu", "sigma_xi", "mu_star", "rho", "s"]


def unpack(th):
    """One measurement-error sd s for every contract (separate short / long errors let the optimiser
    treat the short end as noise)."""
    k, sc, lam, mu, sx, mus, r, s = th
    return dict(kappa=np.exp(k), sigma_chi=np.exp(sc), lam=lam, mu=mu, sigma_xi=np.exp(sx), mu_star=mus,
                rho=np.tanh(r), s_short=np.exp(s), s_long=np.exp(s))


def A(tau, p):
    k, sc, sx, r = p["kappa"], p["sigma_chi"], p["sigma_xi"], p["rho"]
    return (p["mu_star"] * tau - (1 - np.exp(-k * tau)) * p["lam"] / k
            + 0.5 * ((1 - np.exp(-2 * k * tau)) * sc ** 2 / (2 * k) + sx ** 2 * tau
                     + 2 * (1 - np.exp(-k * tau)) * r * sc * sx / k))


def kalman(logF: np.ndarray, tau: np.ndarray, p: dict, x0, P0, store: bool = False):
    k, sc, sx, r = p["kappa"], p["sigma_chi"], p["sigma_xi"], p["rho"]
    G = np.diag([np.exp(-k * DT), 1.0])
    c = np.array([-(1 - np.exp(-k * DT)) * p["lam"] / k, p["mu"] * DT])
    W = np.array([[(1 - np.exp(-2 * k * DT)) * sc ** 2 / (2 * k), (1 - np.exp(-k * DT)) * r * sc * sx / k],
                  [(1 - np.exp(-k * DT)) * r * sc * sx / k, sx ** 2 * DT]])
    x, P = np.asarray(x0, float), np.asarray(P0, float)
    ll, T = 0.0, len(logF)
    xs, Ps = (np.full((T, 2), np.nan), np.full((T, 2, 2), np.nan)) if store else (None, None)
    for t in range(T):
        x, P = c + G @ x, G @ P @ G.T + W                                # predict
        obs = np.isfinite(logF[t])
        if obs.any():
            ta = tau[t, obs]
            Z = np.column_stack([np.exp(-k * ta), np.ones(obs.sum())])
            R = np.diag(np.where(ta < 1.0, p["s_short"], p["s_long"]) ** 2)
            v = logF[t, obs] - (Z @ x + A(ta, p))
            F = Z @ P @ Z.T + R
            try:
                L = np.linalg.cholesky(F)
            except np.linalg.LinAlgError:
                return -1e12, None, None
            a = np.linalg.solve(L, v)
            ll += -0.5 * (obs.sum() * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + a @ a)
            K = P @ Z.T @ np.linalg.inv(F)
            x, P = x + K @ v, (np.eye(2) - K @ Z) @ P
        if store:
            xs[t], Ps[t] = x, P
    return ll, xs, Ps


def fit(logF: pd.DataFrame, tau: pd.DataFrame) -> dict:
    m = (logF.index >= FIT_START) & (logF.index <= FIT_END)
    Y, Tt = logF[m].to_numpy(), tau[m].to_numpy()
    x0, P0 = [0.0, np.nanmean(Y[0])], np.diag([0.1, 0.1])

    def nll(th):
        ll, _, _ = kalman(Y, Tt, unpack(th), x0, P0)
        return -ll

    th0 = np.array([np.log(1.0), np.log(0.3), 0.0, 0.0, np.log(0.2), 0.0, np.arctanh(0.3), np.log(0.02)])
    best = None
    for start in (th0, th0 + np.array([0.7, 0, 0, 0, 0, 0, 0, 0]), th0 + np.array([-0.7, 0.2, 0, 0, -0.3, 0, 0, 0])):
        res = optimize.minimize(nll, start, method="Nelder-Mead", options={"maxiter": 8000, "maxfev": 8000,
                                                                          "xatol": 1e-6, "fatol": 1e-4})
        res = optimize.minimize(nll, res.x, method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    p = unpack(best.x)
    p["loglik"], p["n_weeks"] = -best.fun, int(m.sum())
    return p


# ----------------------------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------------------------
def weekly_on(series: pd.Series, index: pd.DatetimeIndex, lag_weeks: int = 0) -> pd.Series:
    s = series.sort_index()
    s = s.groupby(s.index.to_period("W-FRI")).last()
    s.index = s.index.end_time.normalize()
    target = pd.DatetimeIndex(index).to_period("W-FRI").end_time.normalize()
    return pd.Series(s.shift(lag_weeks).reindex(target).to_numpy(), index=index)


def validation(cfg, fac: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = path(cfg, "processed_dir").parent
    inv = pd.read_csv(data_dir / "EIA" / "inventories.csv", index_col=0, parse_dates=True)
    cot = pd.read_csv(data_dir / "CFTC" / "cot_wti.csv", index_col=0, parse_dates=True)
    idx = fac.index
    dev = lambda s: 100 * (np.log(s) - np.log(s).rolling(52, min_periods=40).mean())   # % vs trailing year
    cand = {
        "Cushing stocks, % vs trailing 52w": weekly_on(dev(inv["CUSHING_STOCKS"].dropna()), idx),
        "US crude stocks, % vs trailing 52w": weekly_on(dev(inv["US_CRUDE_STOCKS"].dropna()), idx),
        "Managed money net long, % of OI": weekly_on(cot["COT_MM_NET_PCT_OI"], idx),
        "Producer net, % of OI": weekly_on(cot["COT_PROD_NET_PCT_OI"], idx),
        "Front spread log CL1 - log CL2": fac["spread12"],
    }
    rows = []
    for name, s in cand.items():
        for f in ("chi", "xi"):
            j = pd.concat([fac[f], s], axis=1).dropna()
            lv = j.corr().iloc[0, 1]
            ch = j.diff().dropna().corr().iloc[0, 1]
            rows.append({"variable": name, "factor": f, "n_weeks": len(j), "corr levels": lv, "corr weekly changes": ch})
    corr = pd.DataFrame(rows)
    ep = []
    for name, (a, b) in EPISODES.items():
        w = fac.loc[a:b]
        ep.append({"episode": name, "weeks": len(w), "chi mean": w["chi"].mean(), "chi min": w["chi"].min(),
                   "chi max": w["chi"].max(), "xi mean ($)": np.exp(w["xi"]).mean(), "spot mean ($)": np.exp(w["logS"]).mean()})
    ep.append({"episode": "all weeks 2000-2026", "weeks": len(fac), "chi mean": fac["chi"].mean(), "chi min": fac["chi"].min(),
               "chi max": fac["chi"].max(), "xi mean ($)": np.exp(fac["xi"]).mean(), "spot mean ($)": np.exp(fac["logS"]).mean()})
    return corr, pd.DataFrame(ep)


def figures(cfg, fac: pd.DataFrame, cushing: pd.Series):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink2, grid = "#52514e", "#e4e3df"
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    ax[0].plot(fac.index, np.exp(fac["logS"]), color="#8a8984", lw=0.8, label="front-month futures")
    ax[0].plot(fac.index, np.exp(fac["xi"]), color="#2a78d6", lw=1.6, label="xi: long-term equilibrium price")
    ax[0].set_ylabel("USD / bbl", color=ink2)
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[1].plot(fac.index, 100 * fac["chi"], color="#eb6834", lw=1.2, label="chi: short-term factor (supply tightness)")
    ax[1].axhline(0, color=ink2, lw=0.6)
    ax[1].set_ylabel("log points x 100 (spot vs equilibrium)", color=ink2)
    ax[1].legend(frameon=False, fontsize=8, loc="lower left")
    for a in ax:
        a.axvspan(pd.Timestamp(FIT_START), pd.Timestamp(FIT_END), color="#e9e7e1", zorder=0)
        a.grid(axis="y", color=grid, lw=0.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax[0].set_title("WTI: Kalman-filtered Schwartz-Smith factors (shaded: estimation window 2018-2024)",
                    loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out(cfg, "factors.png"), dpi=150)
    plt.close(fig)

    j = pd.concat([fac["chi"], cushing], axis=1).dropna()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(j.iloc[:, 1], 100 * j.iloc[:, 0], s=6, alpha=0.4, color="#2a78d6")
    ax.set_xlabel("Cushing stocks, % vs trailing 52-week mean")
    ax.set_ylabel("chi, log points x 100")
    ax.set_title(f"Supply tightness vs Cushing inventories (corr {j.corr().iloc[0, 1]:.2f})", loc="left", fontsize=10)
    ax.axhline(0, color=ink2, lw=0.6)
    ax.axvline(0, color=ink2, lw=0.6)
    fig.tight_layout()
    fig.savefig(out(cfg, "chi_vs_cushing.png"), dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    logF, tau = curve_panel(cfg)
    n_obs = logF.notna().sum(axis=1)
    print(f"weekly panel {logF.index.min().date()} .. {logF.index.max().date()}: {len(logF)} weeks, "
          f"contracts per week median {n_obs.median():.0f} (2000-2017 {n_obs[:'2017'].median():.0f}, "
          f"2018-2024 {n_obs['2018':'2024'].median():.0f}, 2025-26 {n_obs['2025':].median():.0f}), "
          f"max maturity {np.nanmax(tau.to_numpy()):.1f} y")
    p = fit(logF, tau)
    print("parameters:", {k: round(v, 4) if isinstance(v, float) else v for k, v in p.items()})
    Y, Tt = logF.to_numpy(), tau.to_numpy()
    _, xs, Ps = kalman(Y, Tt, p, [0.0, np.nanmean(Y[0])], np.diag([0.1, 0.1]), store=True)
    fac = pd.DataFrame({"chi": xs[:, 0], "xi": xs[:, 1], "sd_chi": np.sqrt(Ps[:, 0, 0]), "sd_xi": np.sqrt(Ps[:, 1, 1]),
                        "logS": xs[:, 0] + xs[:, 1], "spread12": logF["CL1"] - logF["CL2"],
                        "n_contracts": n_obs}, index=logF.index)
    fac.index.name = "week"
    fac.to_csv(out(cfg, "factors_weekly.csv"))
    pd.Series({k: v for k, v in p.items()}).to_csv(out(cfg, "params.csv"), header=["value"])

    # fit quality: pricing errors of the model on the observed contracts
    resid = []
    for t in range(len(Y)):
        o = np.isfinite(Y[t])
        if o.any():
            fit_t = np.exp(-p["kappa"] * Tt[t, o]) * xs[t, 0] + xs[t, 1] + A(Tt[t, o], p)
            resid += list(zip(Tt[t, o], Y[t, o] - fit_t, [logF.index[t]] * o.sum()))
    r = pd.DataFrame(resid, columns=["tau", "err", "week"])
    r["bucket"] = pd.cut(r.tau, [0, 0.25, 1, 3, 10], labels=["< 3 m", "3-12 m", "1-3 y", "3-10 y"])
    fitq = r.groupby("bucket", observed=True).err.agg(lambda e: 100 * np.sqrt(np.mean(e ** 2))).rename("RMSE % of price")

    corr, ep = validation(cfg, fac)
    inv = pd.read_csv(path(cfg, "processed_dir").parent / "EIA" / "inventories.csv", index_col=0, parse_dates=True)
    cush = inv["CUSHING_STOCKS"].dropna()
    figures(cfg, fac, weekly_on(100 * (np.log(cush) - np.log(cush).rolling(52, min_periods=40).mean()), fac.index))
    half_life = np.log(2) / p["kappa"] * 52
    with open(out(cfg, "validation.md"), "w") as fh:
        fh.write("# Schwartz-Smith factors of WTI: estimates and validation\n\n"
                 f"Estimated on {FIT_START} .. {FIT_END} ({p['n_weeks']} weeks), filtered 2000-2026 with fixed "
                 "parameters. chi = short-term deviation (supply tightness), xi = long-term equilibrium (log).\n\n"
                 "## Parameters\n\n" + pd.Series({k: v for k, v in p.items()}).round(4).to_frame("value").to_markdown()
                 + f"\n\nHalf-life of a supply shock (chi): {half_life:.1f} weeks.\n\n"
                 "## Pricing error by maturity (all weeks)\n\n" + fitq.round(2).to_frame().to_markdown()
                 + "\n\n## Does chi mean supply tightness?\n\nCorrelations, weekly. Theory: chi falls when "
                 "inventories are high (glut, contango) and rises when they are scarce.\n\n"
                 + corr.round(3).to_markdown(index=False) + "\n\n## Episodes\n\n" + ep.round(3).to_markdown(index=False) + "\n")
    pd.set_option("display.width", 200)
    print(f"half-life of chi: {half_life:.1f} weeks")
    print(fitq.round(2).to_string())
    print(corr.round(3).to_string(index=False))
    print(ep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
