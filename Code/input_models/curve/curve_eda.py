"""
Exploratory analysis of the WTI futures curve, to respecify the Kalman (Schwartz-Smith) model.

Questions, each tied to a modelling decision
  A  coverage      which maturities are observed when                -> what the model can identify, by period
  B  Samuelson     volatility of futures returns by maturity          -> model-free check of kappa, sigma_chi,
                   (overall; contango vs backwardation)                    sigma_xi; are they constant?
  C  asymmetry     dynamics of the front slope in contango vs          -> linear vs regime-dependent / nonlinear
                   backwardation (persistence, distribution, bounds)       transition for chi
  D  factors       PCA of weekly curve changes                         -> two factors or three
  E  innovations   the fitted model's standardised one-step errors     -> Gaussian homoskedastic Kalman, or a
                   (tails, volatility clustering, autocorrelation)         switching / stochastic-vol state space
  F  data          front-month error near expiry; staleness of the     -> measurement-error design, cleaning
                   deferred Yahoo quotes

Returns are ROLL-ADJUSTED: the k-th nearby's return is always measured on one contract (when the
front expires, today's k-th nearby is compared with yesterday's (k+1)-th), so no roll jump enters.

Outputs (Code/results/curve/eda/): eda.md, eda_*.png

Usage (from Code/):
    python -m input_models.curve.curve_eda          # after kalman_curve (uses its parameters for B and E)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from input_models.curve import kalman_curve as kc
from project import load_config, path

ANN = 252
TAU_BINS = [0, 1 / 12, 2 / 12, 3 / 12, 4 / 12, 1.5, 2.5, 3.5, 5, 7, 10]
TAU_LABELS = ["0-1m", "1-2m", "2-3m", "3-4m", "1-1.5y", "1.5-2.5y", "2.5-3.5y", "3.5-5y", "5-7y", "7-10y"]


def out(cfg, name):
    f = path(cfg, "results_dir", "curve", "eda", name)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


@lru_cache(maxsize=None)
def front_expiry(day: pd.Timestamp) -> pd.Timestamp:
    return kc.nearby_expiries(day, 1)[0]


@lru_cache(maxsize=None)
def expiries(day: pd.Timestamp) -> tuple:
    return tuple(kc.nearby_expiries(day, 5))


def daily_returns(cfg) -> pd.DataFrame:
    """Long table: date, contract id, tau (years, at the end of the day), daily log return (same contract)."""
    data_dir = path(cfg, "processed_dir").parent
    eia = pd.read_csv(data_dir / "EIA" / "futures_curve.csv", index_col=0, parse_dates=True)
    eia = eia[eia.index >= "1999-12-01"].where(eia > 0)
    front = pd.read_csv(path(cfg, "yahoo_dir", "ohlcv_WTI.csv"), index_col=0, parse_dates=True)["Close"]
    front = front[front.index > eia.index.max()].where(front > 0)
    deferred = pd.read_csv(path(cfg, "yahoo_dir", "cl_deferred.csv"), index_col=0, parse_dates=True)
    rows = []
    near = pd.concat([eia, front.rename("CL1").to_frame()]).sort_index()
    days = near.index
    for i in range(1, len(days)):
        t, s = days[i], days[i - 1]
        ex_t = expiries(t)
        rolled = front_expiry(s) < t                                   # yesterday's front has expired
        for k in range(4):
            c = f"CL{k + 1}"
            prev = f"CL{k + 2}" if rolled else c
            if prev not in near or not np.isfinite(near.at[t, c]) or not np.isfinite(near.at[s, prev]):
                continue
            rows.append((t, f"N{k + 1}", (ex_t[k] - t).days / 365.25, np.log(near.at[t, c] / near.at[s, prev]),
                         int(np.busday_count(t.date(), ex_t[k].date()))))
    dl = np.log(deferred).diff()
    for c in deferred.columns:
        e = kc.last_trade(2000 + int(c[-2:]), kc.MONTH_CODES.index(c[2]) + 1)
        r = dl[c].dropna()
        for t, v in r.items():
            tau = (e - t).days / 365.25
            if tau > 0.4:                                               # beyond the nearest four
                rows.append((t, c, tau, v, -1))
    d = pd.DataFrame(rows, columns=["date", "contract", "tau", "ret", "bdays_to_expiry"])
    d["bucket"] = pd.cut(d.tau, TAU_BINS, labels=TAU_LABELS)
    return d


def implied_vol(tau, p):
    k, sc, sx, r = p["kappa"], p["sigma_chi"], p["sigma_xi"], p["rho"]
    return np.sqrt(sc ** 2 * np.exp(-2 * k * tau) + sx ** 2 + 2 * r * sc * sx * np.exp(-k * tau))


def fit_vol_curve(tab: pd.DataFrame):
    """Least squares of the model's volatility curve on the empirical one (model-free kappa, sigmas)."""
    from scipy import optimize
    t, v = tab["tau_mid"].to_numpy(), tab["vol"].to_numpy()

    def loss(th):
        p = dict(kappa=np.exp(th[0]), sigma_chi=np.exp(th[1]), sigma_xi=np.exp(th[2]), rho=np.tanh(th[3]))
        return np.sum((implied_vol(t, p) - v) ** 2)
    res = optimize.minimize(loss, [0.0, np.log(0.3), np.log(0.2), 0.3], method="Nelder-Mead",
                            options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-10})
    th = res.x
    return dict(kappa=np.exp(th[0]), sigma_chi=np.exp(th[1]), sigma_xi=np.exp(th[2]), rho=np.tanh(th[3]))


def roll_weekly(d: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    w = d[d.contract.isin(ids)].copy()
    w["week"] = w.date.dt.to_period("W-FRI")
    return w.pivot_table(index="week", columns="contract", values="ret", aggfunc="sum")


def innovations(cfg):
    """Standardised one-step-ahead errors of the fitted model, per observed contract."""
    logF, tau = kc.curve_panel(cfg)
    p = pd.read_csv(kc.out(cfg, "params.csv"), index_col=0)["value"].to_dict()
    p = {k: float(v) for k, v in p.items() if k not in ("loglik", "n_weeks")}
    Y, T = logF.to_numpy(), tau.to_numpy()
    k, sc, sx, r = p["kappa"], p["sigma_chi"], p["sigma_xi"], p["rho"]
    dt = kc.DT
    G = np.diag([np.exp(-k * dt), 1.0])
    c = np.array([-(1 - np.exp(-k * dt)) * p["lam"] / k, p["mu"] * dt])
    W = np.array([[(1 - np.exp(-2 * k * dt)) * sc ** 2 / (2 * k), (1 - np.exp(-k * dt)) * r * sc * sx / k],
                  [(1 - np.exp(-k * dt)) * r * sc * sx / k, sx ** 2 * dt]])
    x, P = np.array([0.0, np.nanmean(Y[0])]), np.diag([0.1, 0.1])
    rows = []
    for t in range(len(Y)):
        x, P = c + G @ x, G @ P @ G.T + W
        o = np.isfinite(Y[t])
        if o.any():
            ta = T[t, o]
            Z = np.column_stack([np.exp(-k * ta), np.ones(o.sum())])
            R = np.diag(np.full(o.sum(), p["s_short"] ** 2))
            v = Y[t, o] - (Z @ x + kc.A(ta, p))
            F = Z @ P @ Z.T + R
            for j, (tt, vv, ff) in enumerate(zip(ta, v, np.diag(F))):
                rows.append((logF.index[t], logF.columns[o][j], tt, vv / np.sqrt(ff)))
            K = P @ Z.T @ np.linalg.inv(F)
            x, P = x + K @ v, (np.eye(2) - K @ Z) @ P
    return pd.DataFrame(rows, columns=["week", "contract", "tau", "z"]), p


def main():
    cfg = load_config()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink2, grid = "#52514e", "#e4e3df"
    md = ["# WTI futures curve: exploratory analysis for the Kalman model\n"]

    d = daily_returns(cfg)
    d["year"] = d.date.dt.year

    # ---- A coverage -------------------------------------------------------------------------
    cov = d.groupby(["year", "bucket"], observed=False).size().unstack().fillna(0).astype(int)
    md += ["## A. Coverage: daily return observations by maturity bucket and year\n",
           cov.loc[[y for y in (2000, 2005, 2010, 2015, 2017, 2018, 2020, 2022, 2024, 2025, 2026) if y in cov.index]]
           .to_markdown(), ""]

    # ---- B Samuelson effect --------------------------------------------------------------------
    p_fit = pd.read_csv(kc.out(cfg, "params.csv"), index_col=0)["value"].to_dict()
    both = d[(d.date >= kc.FIT_START) & (d.date <= kc.FIT_END)]
    vt = both.groupby("bucket", observed=True).agg(vol=("ret", lambda x: np.sqrt(ANN) * x.std()),
                                                   tau_mid=("tau", "median"), n=("ret", "size")).reset_index()
    vt["model (Kalman fit)"] = implied_vol(vt.tau_mid.to_numpy(), p_fit)
    pf = fit_vol_curve(vt)
    vt["model (fit to this curve)"] = implied_vol(vt.tau_mid.to_numpy(), pf)
    # conditional curves: contango vs backwardation (front slope at the previous day)
    near = d[d.contract.isin(["N1", "N2"])].pivot_table(index="date", columns="contract", values="tau")
    lv = pd.read_csv(path(cfg, "processed_dir").parent / "EIA" / "futures_curve.csv", index_col=0, parse_dates=True)
    slope = (np.log(lv["CL1"].where(lv["CL1"] > 0)) - np.log(lv["CL2"])).rename("slope12")
    both = both.merge(slope.shift(1).rename("slope_lag"), left_on="date", right_index=True, how="left")
    cond = {}
    for name, m in {"backwardation (CL1 > CL2)": both.slope_lag > 0,
                    "contango (CL1 < CL2)": both.slope_lag < 0}.items():
        cond[name] = both[m].groupby("bucket", observed=True)["ret"].std() * np.sqrt(ANN)
    cond = pd.DataFrame(cond)
    pre = d[(d.date < kc.FIT_START) & d.contract.str.startswith("N")]
    pre_v = pre.groupby("bucket", observed=True)["ret"].std() * np.sqrt(ANN)
    md += ["## B. Volatility term structure (Samuelson effect), annualised, 2018-01 .. 2024-04\n",
           vt.round(3).to_markdown(index=False),
           f"\nModel-free fit of the vol curve: kappa {pf['kappa']:.2f}, sigma_chi {pf['sigma_chi']:.3f}, "
           f"sigma_xi {pf['sigma_xi']:.3f}, rho {pf['rho']:.2f} (Kalman: kappa {p_fit['kappa']:.2f}, sigma_chi "
           f"{p_fit['sigma_chi']:.3f}, sigma_xi {p_fit['sigma_xi']:.3f}, rho {p_fit['rho']:.2f}).\n",
           "Conditional volatility by maturity (2018-2024):\n", cond.round(3).to_markdown(),
           "\nShort end before 2018 (2000-2017):\n", pre_v.round(3).to_frame("vol").to_markdown(), ""]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(vt.tau_mid, vt.vol, "o", color="#0b0b0b", label="empirical 2018-24")
    tt = np.linspace(0.02, 9, 200)
    ax.plot(tt, implied_vol(tt, p_fit), color="#2a78d6", label="Kalman fit")
    ax.plot(tt, implied_vol(tt, pf), color="#eb6834", ls="--", label="fit to the vol curve")
    for name, col in (("backwardation (CL1 > CL2)", "#1baf7a"), ("contango (CL1 < CL2)", "#a05195")):
        ax.plot(vt.tau_mid, cond[name].reindex(vt.bucket).to_numpy(), "s", ms=4, color=col, label=name)
    ax.set_xlabel("time to expiry, years")
    ax.set_ylabel("annualised vol of daily returns")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(color=grid, lw=0.6)
    ax.set_title("Samuelson effect: futures volatility falls with maturity", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out(cfg, "eda_vol_term_structure.png"), dpi=150)
    plt.close(fig)

    # ---- C asymmetry of the front slope ---------------------------------------------------------
    sl = slope.dropna()
    sl = sl[sl.index >= "2000-01-01"]
    sw = sl.groupby(sl.index.to_period("W-FRI")).last()
    ann = 100 * 12 * sw                                                  # % per year (CL1 vs CL2 ~ 1 month apart)
    lag, cur = ann.shift(1), ann
    ar = {}
    for name, m in {"after contango week": lag < 0, "after backwardation week": lag > 0, "all": lag.notna()}.items():
        x, y = lag[m].dropna(), cur[m].reindex(lag[m].dropna().index)
        b = np.polyfit(x, y, 1)[0]
        ar[name] = {"weeks": len(x), "AR(1) slope": b, "half-life (weeks)": np.log(0.5) / np.log(b) if 0 < b < 1 else np.inf}
    q = ann.quantile([0.01, 0.05, 0.5, 0.95, 0.99])
    md += ["## C. Front slope (log CL1 - log CL2, x12, % per year): distribution and persistence\n",
           f"Share of weeks in backwardation: {(ann > 0).mean():.2f}. Skewness {stats.skew(ann.dropna()):.2f}, "
           f"kurtosis {stats.kurtosis(ann.dropna()):.1f}. Quantiles 1/5/50/95/99%: "
           + ", ".join(f"{v:.1f}" for v in q) + "\n", pd.DataFrame(ar).T.round(3).to_markdown(), ""]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(ann.clip(-150, 60), bins=120, color="#2a78d6")
    ax[0].set_xlabel("front slope, % per year (clipped at -150)")
    ax[0].set_title("Contango has a long tail (storage crises); backwardation is bounded less sharply", loc="left", fontsize=9)
    ax[1].scatter(lag, cur, s=4, alpha=0.4, color="#2a78d6")
    ax[1].plot([-150, 60], [-150, 60], color=ink2, lw=0.6)
    ax[1].set_xlim(-150, 60)
    ax[1].set_ylim(-150, 60)
    ax[1].set_xlabel("slope last week")
    ax[1].set_ylabel("slope this week")
    for a in ax:
        a.grid(color=grid, lw=0.6)
    fig.tight_layout()
    fig.savefig(out(cfg, "eda_slope.png"), dpi=150)
    plt.close(fig)

    # ---- D PCA of weekly curve changes ---------------------------------------------------------
    def pca_share(W: pd.DataFrame):
        W = W.dropna()
        ev, vec = np.linalg.eigh(np.cov(W.to_numpy().T))
        order = np.argsort(ev)[::-1]
        return ev[order] / ev.sum(), vec[:, order], len(W)
    near_w = roll_weekly(d[d.date < "2024-04-06"], ["N1", "N2", "N3", "N4"])
    sh_near, vec_near, n_near = pca_share(near_w[["N1", "N2", "N3", "N4"]])
    # 2018-2024 with three deferred contracts nearest 1.5 / 3 / 6 years each week
    dd = d[(d.date >= kc.FIT_START) & (d.date <= kc.FIT_END)].copy()
    dd["week"] = dd.date.dt.to_period("W-FRI")
    cols = {}
    for target, name in ((1.5, "D1.5y"), (3.0, "D3y"), (6.0, "D6y")):
        defs = dd[~dd.contract.str.startswith("N")]
        pick = defs.loc[(defs.tau - target).abs().groupby(defs.week).idxmin()] if len(defs) else defs
        ids = dict(zip(pick.week, pick.contract))
        sub = defs[defs.apply(lambda r: ids.get(r.week) == r.contract, axis=1)]
        cols[name] = sub.groupby("week")["ret"].sum()
    full_w = roll_weekly(dd, ["N1", "N2", "N3", "N4"]).join(pd.DataFrame(cols))
    sh_full, vec_full, n_full = pca_share(full_w)
    md += ["## D. PCA of weekly curve changes\n",
           f"Contracts 1-4, 2000-2024 ({n_near} weeks): variance shares "
           + ", ".join(f"PC{i + 1} {100 * s:.2f}%" for i, s in enumerate(sh_near[:3])) + ".\n",
           f"Contracts 1-4 + deferred 1.5 / 3 / 6 y, 2018-2024 ({n_full} weeks): "
           + ", ".join(f"PC{i + 1} {100 * s:.2f}%" for i, s in enumerate(sh_full[:4])) + ".\n",
           "Loadings (2018-2024):\n", pd.DataFrame(vec_full[:, :3], index=full_w.columns,
                                                   columns=["PC1", "PC2", "PC3"]).round(3).to_markdown(), ""]

    # ---- E innovations of the fitted model -------------------------------------------------------
    inn, _ = innovations(cfg)
    inn["bucket"] = pd.cut(inn.tau, [0, 1 / 12, 4 / 12, 2, 10], labels=["front (<1m)", "1-4m", "1-2y", "2y+"])
    erows = []
    for b, g in inn.groupby("bucket", observed=True):
        z = g.sort_values("week").groupby("week")["z"].mean()
        lb = stats.pearsonr(z[1:].to_numpy(), z[:-1].to_numpy())[0]
        sq = stats.pearsonr((z ** 2)[1:].to_numpy(), (z ** 2)[:-1].to_numpy())[0]
        erows.append({"maturity": b, "n": len(g), "sd (1 if well specified)": g.z.std(), "excess kurtosis": stats.kurtosis(g.z),
                      "autocorr z (lag 1)": lb, "autocorr z^2 (lag 1)": sq, "share |z| > 3": (g.z.abs() > 3).mean()})
    by_year = inn.assign(year=inn.week.dt.year).groupby("year").z.apply(lambda z: np.sqrt(np.mean(z ** 2)))
    md += ["## E. The fitted model's standardised one-step innovations (weekly)\n",
           pd.DataFrame(erows).round(3).to_markdown(index=False),
           "\nRMS of z by year (1 = the model's own uncertainty is right):\n",
           by_year.round(2).to_frame("rms z").T.to_markdown(), ""]
    fig, ax = plt.subplots(figsize=(11, 3.2))
    wz = inn.groupby("week").z.apply(lambda z: np.sqrt(np.mean(z ** 2)))
    ax.plot(wz.index, wz.values, color="#eb6834", lw=0.8)
    ax.axhline(1, color=ink2, lw=0.6)
    ax.set_yscale("log")
    ax.set_title("Weekly RMS of standardised innovations (log scale; 1 = well calibrated)", loc="left", fontsize=10)
    ax.grid(color=grid, lw=0.6)
    fig.tight_layout()
    fig.savefig(out(cfg, "eda_innovations.png"), dpi=150)
    plt.close(fig)

    # ---- F data quality -------------------------------------------------------------------------
    n1 = d[d.contract == "N1"].copy()
    n1["days_bin"] = pd.cut(n1.bdays_to_expiry, [-1, 2, 5, 10, 25], labels=["0-2", "3-5", "6-10", "11-25"])
    exp_vol = n1.groupby("days_bin", observed=True)["ret"].agg(lambda x: np.sqrt(ANN) * x.std())
    exp_vol_ex20 = n1[(n1.date < "2020-03-01") | (n1.date > "2020-06-30")].groupby("days_bin", observed=True)["ret"] \
        .agg(lambda x: np.sqrt(ANN) * x.std())
    defs = d[~d.contract.str.startswith("N")]
    stale = defs.groupby("year").apply(lambda g: pd.Series({"share zero returns": (g.ret == 0).mean(),
                                                            "lag-1 autocorr": g.sort_values("date").groupby("contract")["ret"]
                                                            .apply(lambda x: x.autocorr()).median()}))
    md += ["## F. Data quality\n", "Front-month volatility by business days to expiry (annualised):\n",
           pd.DataFrame({"all": exp_vol, "excluding Mar-Jun 2020": exp_vol_ex20}).round(3).to_markdown(),
           "\nDeferred Yahoo contracts by year (stale quotes show up as zero returns and negative autocorrelation):\n",
           stale.round(3).to_markdown(), ""]

    text = "\n".join(md)
    out(cfg, "eda.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
