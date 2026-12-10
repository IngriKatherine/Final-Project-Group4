"""
Regime-switching state space for the WTI curve: the three-factor model of kalman_curve_v2 filtered with the
Kim (1994) filter, so the factor variances switch between a calm and a stressed regime (the HMM merged into
the Kalman filter).

    regime S_t in {calm, stressed}, Markov with constant transition probabilities p_00, p_11
    Q_t(S_t) = h(S_t) * D_t W D_t,   h(calm) = 1,  h(stressed) = 1 + exp(eta) > 1
    D_t = diag(r_t^beta_f, r_t^beta_s, r_t^beta_xi)    (lagged realised-vol ratio, as in kalman_curve_v2)

Kim filter: for every pair (S_{t-1} = i, S_t = j) run one Kalman step, weight the four results by
Pr(i, j | data to t), and collapse to one mean and covariance per regime (Kim and Nelson 1999, ch. 5).
The filtered stressed-regime probability uses only data to week t, so it can be a model input.

Calibration of a mixture forecast is checked with the PIT: u = P(log F <= observed | data to t-1), and
z = Phi^-1(u) is N(0, 1) if the predictive distribution is right (for the Gaussian specs z is the usual
standardised innovation, so all specs are compared on the same footing).

Specs (all three factors, short / long measurement errors; the early-deferred error of v2 came out at its
bound, 1.0, and is dropped)
  M3v    one volatility exponent for both chi factors (v2's M3v)
  M3v3   separate exponents for chi_f, chi_s, xi
  K3e    regimes, no realised-vol scaling          (the HMM alone)
  K3v    regimes + separate exponents               (both)

Outputs (Code/results/curve/kim/): comparison.md, theta_<spec>.npy, params_<spec>.csv, states_<spec>.csv,
                                   regimes.png, pit_by_year.png

Usage (from Code/):
    python -m input_models.curve.kim_curve --spec K3v      # fit one spec (run the four in parallel)
    python -m input_models.curve.kim_curve --report        # after the fits
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
from numba import njit
from scipy import optimize, stats

from input_models.curve import kalman_curve as kc
from input_models.curve import kalman_curve_v2 as v2
from input_models.curve.kalman_curve_v2 import _A, _g, DT, FIT_START, FIT_END
from project import load_config, path

SPECS = {"M3v": (2, False), "M3v3": (3, False), "K3e": (0, True), "K3v": (3, True)}   # n betas, regimes


def out(cfg, name):
    f = path(cfg, "results_dir", "curve", "kim", name)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


# ----------------------------------------------------------------------------------------------
# Kim filter (numba)
# ----------------------------------------------------------------------------------------------
@njit(cache=True)
def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@njit(cache=True)
def _kim(Y, TAU, S, scale, kap, Sig, lam, mu, mustar, h, Ptr, x0, P0, store):
    T, M = Y.shape
    n = kap.shape[0]
    G = np.exp(-kap * DT)
    GG = np.outer(G, G)
    c = np.zeros(n)
    c[n - 1] = mu * DT
    W = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            W[i, j] = Sig[i, j] * _g(kap[i] + kap[j], DT)
    # stationary distribution as the initial regime probabilities
    p01, p10 = 1.0 - Ptr[0, 0], 1.0 - Ptr[1, 1]
    pi = np.array([p10 / (p01 + p10), p01 / (p01 + p10)])
    x = np.empty((2, n))
    P = np.empty((2, n, n))
    for i in range(2):
        x[i] = x0
        P[i] = P0
    ll = 0.0
    xs = np.full((T, n), np.nan)
    prob = np.full((T, 2), np.nan)
    pit = np.full((T, M), np.nan)
    xij = np.empty((2, 2, n))
    Pij = np.empty((2, 2, n, n))
    lij = np.empty((2, 2))
    for t in range(T):
        Q = W * np.outer(scale[t], scale[t])
        idx = np.where(np.isfinite(Y[t]))[0]
        m = idx.shape[0]
        prior = np.empty((2, 2))
        for i in range(2):
            for j in range(2):
                prior[i, j] = pi[i] * Ptr[i, j]
        if m > 0:
            H = np.empty((m, n))
            a_tau = np.empty(m)
            for k in range(m):
                ta = TAU[t, idx[k]]
                for q in range(n):
                    H[k, q] = np.exp(-kap[q] * ta)
                a_tau[k] = _A(ta, kap, Sig, lam, mustar)
            R = np.zeros((m, m))
            for k in range(m):
                R[k, k] = S[t, idx[k]] ** 2
            vv = np.empty((2, 2, m))
            fd = np.empty((2, 2, m))
        for i in range(2):
            xp = c + G * x[i]
            for j in range(2):
                Pp = GG * P[i] + h[j] * Q
                if m == 0:
                    xij[i, j] = xp
                    Pij[i, j] = Pp
                    lij[i, j] = 0.0
                    continue
                v = np.empty(m)
                for k in range(m):
                    v[k] = Y[t, idx[k]] - (H[k] @ xp + a_tau[k])
                PHt = Pp @ H.T
                F = H @ PHt + R
                F = 0.5 * (F + F.T)
                for k in range(m):
                    if not F[k, k] > 0:
                        return -1e12, xs, prob, pit
                L = np.linalg.cholesky(F)
                a = np.linalg.solve(L, v)
                lij[i, j] = -0.5 * (m * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + a @ a)
                K = PHt @ np.linalg.inv(F)
                xij[i, j] = xp + K @ v
                Pn = Pp - K @ H @ Pp
                Pij[i, j] = 0.5 * (Pn + Pn.T)
                for k in range(m):
                    vv[i, j, k] = v[k]
                    fd[i, j, k] = F[k, k]
        # posterior over (i, j)
        mx = -1e300
        for i in range(2):
            for j in range(2):
                if prior[i, j] > 0:
                    z = np.log(prior[i, j]) + lij[i, j]
                    if z > mx:
                        mx = z
        tot = 0.0
        post = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                if prior[i, j] > 0:
                    post[i, j] = np.exp(np.log(prior[i, j]) + lij[i, j] - mx)
                    tot += post[i, j]
        ll += mx + np.log(tot)
        post /= tot
        if store and m > 0:
            for k in range(m):
                u = 0.0
                for i in range(2):
                    for j in range(2):
                        u += prior[i, j] * _phi(vv[i, j, k] / np.sqrt(fd[i, j, k]))
                pit[t, idx[k]] = u
        # collapse to one state per regime j
        for j in range(2):
            pj = post[0, j] + post[1, j]
            pi[j] = pj
            xm = np.zeros(n)
            for i in range(2):
                xm += post[i, j] * xij[i, j]
            xm /= max(pj, 1e-300)
            Pm = np.zeros((n, n))
            for i in range(2):
                d = xij[i, j] - xm
                Pm += post[i, j] * (Pij[i, j] + np.outer(d, d))
            Pm /= max(pj, 1e-300)
            x[j] = xm
            P[j] = Pm
        if store:
            xs[t] = pi[0] * x[0] + pi[1] * x[1]
            prob[t, 0] = pi[0]
            prob[t, 1] = pi[1]
    return ll, xs, prob, pit


# ----------------------------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------------------------
def k_params(nb, reg):
    return 2 + 6 + 2 + 2 + 2 + nb + (3 if reg else 0)


def unpack(th, nb, reg):
    th = np.asarray(th, float)
    ks = np.exp(th[0]); kf = ks + np.exp(th[1])
    kap = np.array([kf, ks, 0.0])
    L = np.zeros((3, 3)); i = 2
    for r in range(3):
        for c in range(r + 1):
            L[r, c] = np.exp(th[i]) if r == c else th[i]
            i += 1
    lam = th[i:i + 2].copy(); i += 2
    mu, mustar = th[i], th[i + 1]; i += 2
    s_short, s_long = np.exp(th[i]), np.exp(th[i + 1]); i += 2
    if nb == 0:
        beta = np.zeros(3)
    elif nb == 2:
        beta = np.array([th[i], th[i], th[i + 1]])
    else:
        beta = th[i:i + 3].copy()
    i += nb
    if reg:
        h = np.array([1.0, 1.0 + np.exp(th[i])])
        p00, p11 = 1 / (1 + np.exp(-th[i + 1])), 1 / (1 + np.exp(-th[i + 2]))
    else:
        h, p00, p11 = np.array([1.0, 1.0]), 0.5, 0.5          # two identical regimes = the plain Kalman filter
    return dict(n=3, kap=kap, Sig=L @ L.T, lam=lam, mu=mu, mustar=mustar, s_short=s_short, s_long=s_long,
                early=1.0, beta=beta, h=h, Ptr=np.array([[p00, 1 - p00], [1 - p11, p11]]), reg=reg)


def bounds(nb, reg):
    b = [(np.log(0.01), np.log(5.0)), (np.log(0.5), np.log(52.0))]
    for r in range(3):
        for c in range(r + 1):
            b.append((np.log(0.005), np.log(3.0)) if r == c else (-3.0, 3.0))
    b += [(-2.0, 2.0)] * 2 + [(-1.0, 1.0)] * 2 + [(np.log(1e-4), np.log(0.2))] * 2
    b += [(-1.0, 3.0)] * nb
    b += [(np.log(0.05), np.log(50.0)), (-6.0, 9.0), (-6.0, 9.0)] if reg else []
    return b


def start_values(cfg, nb, reg):
    """From v2's fitted M3e / M3v (early-deferred error dropped)."""
    src = "M3v" if nb else "M3e"
    th = np.load(v2.out(cfg, f"theta_{src}.npy"))
    base = list(th[:14])                                     # kappas, L, lambda, mu, mu*, s_short, s_long
    if nb == 2:
        base += [th[15], th[16]]
    elif nb == 3:
        base += [th[15], th[15], th[16]]
    if reg:
        base += [np.log(3.0), np.log(0.97 / 0.03), np.log(0.85 / 0.15)]
    return np.array(base)


def run(p, Y, TAU, ratio, store=False):
    S = np.where(TAU < 1.0, p["s_short"], p["s_long"])
    S = np.where(np.isfinite(TAU), S, 1.0)
    TAUc = np.where(np.isfinite(TAU), TAU, 0.0)
    r = ratio.to_numpy() if hasattr(ratio, "to_numpy") else ratio
    scale = r[:, None] ** p["beta"][None, :]
    x0 = np.zeros(3); x0[-1] = np.nanmean(Y[0])
    return _kim(Y, TAUc, S, scale, p["kap"], p["Sig"], p["lam"], p["mu"], p["mustar"], p["h"], p["Ptr"],
                x0, np.eye(3) * 0.1, store)


def fit_spec(cfg, spec, starts=4):
    nb, reg = SPECS[spec]
    logF, tau, ratio, _, _, fitm = v2.panel(cfg)
    Y, T_, rr = logF[fitm].to_numpy(), tau[fitm].to_numpy(), ratio[fitm].to_numpy()
    b = bounds(nb, reg)
    lo, hi = np.array([x for x, _ in b]), np.array([x for _, x in b])

    def nll(th):
        ll = run(unpack(th, nb, reg), Y, T_, rr)[0]
        return 1e12 if not np.isfinite(ll) else -ll

    th0 = np.clip(start_values(cfg, nb, reg), lo, hi)
    rng = np.random.default_rng(0)
    best = None
    for s in range(starts):
        st = th0 if s == 0 else np.clip(th0 + rng.normal(0, 0.25, len(th0)), lo, hi)
        r = optimize.minimize(nll, st, method="Nelder-Mead",
                              options={"maxiter": 15000, "maxfev": 15000, "xatol": 1e-7, "fatol": 1e-6, "adaptive": True})
        r = optimize.minimize(nll, np.clip(r.x, lo, hi), method="L-BFGS-B", bounds=b)
        print(f"{spec} start {s}: loglik {-r.fun:.2f}", flush=True)
        if best is None or r.fun < best.fun:
            best = r
    np.save(out(cfg, f"theta_{spec}.npy"), best.x)
    return best


# ----------------------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------------------
def describe(p, ll, k, n_obs):
    sd = np.sqrt(np.diag(p["Sig"]))
    corr = p["Sig"] / np.outer(sd, sd)
    d = {"kappa_chi_f": p["kap"][0], "half_life_weeks_chi_f": np.log(2) / p["kap"][0] * 52,
         "kappa_chi_s": p["kap"][1], "half_life_weeks_chi_s": np.log(2) / p["kap"][1] * 52,
         "sigma_chi_f": sd[0], "sigma_chi_s": sd[1], "sigma_xi": sd[2],
         "rho_f_s": corr[0, 1], "rho_f_xi": corr[0, 2], "rho_s_xi": corr[1, 2],
         "lambda_f": p["lam"][0], "lambda_s": p["lam"][1], "mu": p["mu"], "mu_star": p["mustar"],
         "s_short": p["s_short"], "s_long": p["s_long"],
         "beta_f": p["beta"][0], "beta_s": p["beta"][1], "beta_xi": p["beta"][2]}
    if p["reg"]:
        p00, p11 = p["Ptr"][0, 0], p["Ptr"][1, 1]
        d.update({"stressed variance multiple h": p["h"][1], "stressed vol multiple sqrt(h)": np.sqrt(p["h"][1]),
                  "p_calm->calm": p00, "p_stress->stress": p11,
                  "expected calm spell (weeks)": 1 / (1 - p00), "expected stress spell (weeks)": 1 / (1 - p11),
                  "stationary share stressed": (1 - p00) / (2 - p00 - p11)})
    d.update(loglik=ll, n_params=k, BIC=-2 * ll + k * np.log(n_obs), AIC=-2 * ll + 2 * k)
    return d


def calibration(spec, pit, logF, tau, fitm):
    u = pd.DataFrame(pit, index=logF.index, columns=logF.columns)
    z = pd.DataFrame(stats.norm.ppf(u.clip(1e-10, 1 - 1e-10)), index=logF.index, columns=logF.columns)
    zz = z.stack().rename("z").reset_index()
    zz.columns = ["week", "contract", "z"]
    tt = tau.stack().rename("tau").reset_index()
    tt.columns = ["week", "contract", "tau"]
    zz = zz.merge(tt, on=["week", "contract"])
    zz["bucket"] = pd.cut(zz.tau, [-1e-9, 1 / 12, 4 / 12, 2, 10], labels=["front", "1-4m", "1-2y", "2y+"])
    by_year = zz.assign(year=zz.week.dt.year).groupby("year").z.apply(lambda s: np.sqrt(np.mean(s ** 2)))
    infit = zz.week.between(pd.Timestamp(FIT_START), pd.Timestamp(FIT_END))
    pre, post = zz.week < pd.Timestamp(FIT_START), zz.week > pd.Timestamp(FIT_END)
    d = {"log-RMS-z spread across years (sd)": np.log(by_year).std(),
         "RMS z in fit window": np.sqrt(np.mean(zz[infit].z ** 2)),
         "RMS z 2000-2017 (out of window)": np.sqrt(np.mean(zz[pre].z ** 2)),
         "RMS z 2024-04..2026 (out of window)": np.sqrt(np.mean(zz[post].z ** 2))}
    for b in ("front", "1-4m"):
        g = zz[zz.bucket == b]
        w = g.groupby("week").z.mean()
        d[f"{b}: excess kurt (PIT z)"] = stats.kurtosis(g.z)
        d[f"{b}: ac z^2"] = w.pow(2).autocorr()
        d[f"{b}: share |z| > 3 (normal 0.0027)"] = (g.z.abs() > 3).mean()
    # PIT uniformity (KS) on the front, all weeks and out of window
    g = u.stack().rename("u").reset_index()
    g.columns = ["week", "contract", "u"]
    g = g.merge(tt, on=["week", "contract"])
    front = g[g.tau < 1 / 12]
    d["front PIT KS stat (all)"] = stats.kstest(front.u, "uniform").statistic
    d["front PIT KS stat (out of window)"] = stats.kstest(front[~front.week.between(pd.Timestamp(FIT_START),
                                                                                  pd.Timestamp(FIT_END))].u, "uniform").statistic
    return d, by_year


def report():
    cfg = load_config()
    logF, tau, ratio, _, _, fitm = v2.panel(cfg)
    n_obs = int(np.isfinite(logF[fitm].to_numpy()).sum())
    Y, T_ = logF.to_numpy(), tau.to_numpy()
    P, D, Yr, states = {}, {}, {}, {}
    for spec, (nb, reg) in SPECS.items():
        f = out(cfg, f"theta_{spec}.npy")
        if not f.exists():
            print("missing", spec)
            continue
        p = unpack(np.load(f), nb, reg)
        ll = run(p, logF[fitm].to_numpy(), tau[fitm].to_numpy(), ratio[fitm].to_numpy())[0]
        P[spec] = describe(p, ll, k_params(nb, reg), n_obs)
        pd.Series(P[spec]).to_csv(out(cfg, f"params_{spec}.csv"), header=["value"])
        _, xs, prob, pit = run(p, Y, T_, ratio.to_numpy(), store=True)
        D[spec], Yr[spec] = calibration(spec, pit, logF, tau, fitm)
        st = pd.DataFrame(xs, index=logF.index, columns=["chi_f", "chi_s", "xi"])
        st["p_stress"] = prob[:, 1] if reg else np.nan
        st["vol_ratio"] = ratio
        st.index.name = "week"
        st.to_csv(out(cfg, f"states_{spec}.csv"))
        states[spec] = st
    P, D, Yr = pd.DataFrame(P), pd.DataFrame(D), pd.DataFrame(Yr)
    lr = []
    for a, b in (("M3v", "M3v3"), ("M3v3", "K3v"), ("K3e", "K3v")):
        if a in P and b in P:
            stat = 2 * (P.at["loglik", b] - P.at["loglik", a])
            df = P.at["n_params", b] - P.at["n_params", a]
            note = "regime parameters unidentified under the null: chi2 p is only indicative" if "K" in b and "K" not in a else ""
            lr.append({"restricted": a, "general": b, "LR": stat, "df": int(df), "chi2 p": stats.chi2.sf(stat, df), "note": note})

    # stress probability by episode (the comparison with a returns HMM and OVX is on branch acarlisle8-queue)
    epi = []
    for s_ in [s_ for s_ in ("K3e", "K3v") if s_ in states]:
        ps = states[s_]["p_stress"]
        for name, (a_, b_) in kc.EPISODES.items():
            epi.append({"spec": s_, "episode": name, "mean p_stress": ps.loc[a_:b_].mean()})
        epi.append({"spec": s_, "episode": "calm reference 2013", "mean p_stress": ps.loc["2013"].mean()})
        epi.append({"spec": s_, "episode": "calm reference 2017", "mean p_stress": ps.loc["2017"].mean()})

    md = ["# Regime-switching (Kim filter) curve model\n",
          f"Fit {FIT_START} .. {FIT_END} ({int(fitm.sum())} weeks, {n_obs} observations); filtered 2000-2026 with fixed "
          "parameters. Calibration uses PIT z = Phi^-1(predictive CDF at the observation): N(0,1) if right.\n",
          "## Parameters\n", P.round(4).to_markdown(), "\n## Likelihood-ratio tests (fit window)\n",
          pd.DataFrame(lr).round(4).to_markdown(index=False),
          "\n## Calibration (all weeks 2000-2026 unless stated)\n", D.round(3).to_markdown(),
          "\n## RMS PIT z by year\n", Yr.round(2).to_markdown()]
    if epi:
        md += ["\n## Stress probability by episode\n",
               pd.DataFrame(epi).pivot(index="episode", columns="spec", values="mean p_stress").round(3).to_markdown()]
    text = "\n".join(md) + "\n"
    out(cfg, "comparison.md").write_text(text, encoding="utf-8")
    figures(cfg, Yr, states)
    print(text)


def figures(cfg, Yr, states):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink2, grid = "#52514e", "#e4e3df"
    cols = {"M3v": "#8a8984", "M3v3": "#2a78d6", "K3e": "#eb6834", "K3v": "#1baf7a"}
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for s, c in cols.items():
        if s in Yr:
            ax.plot(Yr.index, Yr[s], marker="o", ms=3, lw=1.2, color=c, label=s)
    ax.axhline(1, color=ink2, lw=0.6)
    ax.axvspan(2018, 2024.3, color="#e9e7e1", zorder=0)
    ax.set_yscale("log")
    ax.set_ylabel("RMS PIT z")
    ax.set_title("Calibration by year (1 = right; shaded: fit window)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=4)
    ax.grid(color=grid, lw=0.6)
    fig.tight_layout()
    fig.savefig(out(cfg, "pit_by_year.png"), dpi=150)
    plt.close(fig)

    regs = [s for s in ("K3v", "K3e") if s in states]
    if not regs:
        return
    st = states[regs[0]]
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    ax[0].plot(st.index, np.exp(st[["chi_f", "chi_s", "xi"]].sum(axis=1)), color="#0b0b0b", lw=0.8, label="filtered spot")
    ax[0].plot(st.index, np.exp(st["xi"]), color="#2a78d6", lw=1.4, label="xi: equilibrium")
    ax[0].set_ylabel("USD / bbl")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    for s, c in (("K3v", "#1baf7a"), ("K3e", "#eb6834")):
        if s in states:
            ax[1].plot(states[s].index, states[s]["p_stress"], color=c, lw=0.9, label=f"{s}: P(stressed), filtered")
    ax[1].set_ylim(-0.02, 1.02)
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    for a in ax:
        a.axvspan(pd.Timestamp(FIT_START), pd.Timestamp(FIT_END), color="#e9e7e1", zorder=0)
        a.grid(axis="y", color=grid, lw=0.6)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[0].set_title("WTI curve: equilibrium and the curve's stressed-regime probability (shaded: fit window)",
                    loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out(cfg, "regimes.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", choices=list(SPECS))
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
    else:
        fit_spec(load_config(), a.spec)


if __name__ == "__main__":
    main()
