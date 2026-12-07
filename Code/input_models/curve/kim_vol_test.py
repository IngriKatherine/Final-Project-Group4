"""
Test A: K3v (the futures-curve model) as a volatility forecaster, against the benchmarks of
main_model/heston_experiments.py (naive 22-day, HAR-RV, GARCH(1,1)) and the main model's network with
variance heads (neural Heston and free heads, encoder = main's best rolling_select base model).

History: first run on #32's config with rolling years 2019-2024 (2025 / 2026 seen) and an OVX benchmark
(branch acarlisle8-queue). On main the protocol is rolling_select's: rolling years 2019-2025 decide,
2026 is seen only. OVX is not part of the group's comparison set and was dropped (it did not change the
outcome of the first run: nothing passed with or without it).

Plan, fixed before running (do not change after seeing results)
  Origins      exactly those of heston_experiments (its saved predictions: rolling years 2019-2025 test
               days, plus 2026 as the seen year), and its target: realised variance
               RV(t, h) = sum of squared daily WTI log returns over t+1 .. t+h, h = 1, 5, 20
  Parameters   the rolling refit for the period (kim_rolling.py: fit 2000-01 .. Y-2, the benchmarks'
               training rows; 2026: .. 2024)
  Forecast     variance of the front contract's log change over h trading days, conditional on the
               filtered state at t:
                 Var = sum_{k=1..h} m_k H G^(h-k) Q G^(h-k)' H',   H = exp(-kappa tau_front)
               Q = the model's state covariance over one trading day (dt = 1/252), scaled by
               diag(r^beta) with r = today's 20-day realised vol of the front contract over its fit-window
               median (held fixed over the horizon); m_k = the expected regime variance multiple at step k,
               pi_t P^(k/5) h, from the latest filtered regime probabilities (week ending on or before t)
  Arms         k3v_raw     the forecast as is
               k3v_scaled  x the ratio of mean RV(t, 5) to mean forecast on the training rows (t + 5
                           <= train_end)
  Loss         QLIKE with heston_experiments' floor
  Decision     k3v_scaled BEATS a benchmark at a horizon if (a) lower QLIKE in a majority of the rolling
               years and (b) Diebold-Mariano on QLIKE, pooled over the rolling years, Holm over
               3 benchmarks (naive, HAR, GARCH) x 3 horizons, p < 0.05. k3v_raw and the two networks
               are reported only.

Outputs (Code/results/curve/vol_test/): by_year.csv, pooled.csv, summary.md

Usage (from Code/):  python -m input_models.curve.kim_vol_test
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from input_models.curve import kalman_curve as kc
from input_models.curve import kalman_curve_v2 as v2
from input_models.curve import kim_curve as km
from input_models.curve import kim_rolling as kr
from input_models.curve.kalman_curve_v2 import _g
from main_model.data import load_levels
from main_model.heston_experiments import DEFAULT_CANDIDATE, dm_loss, load_year, qlike
from main_model.rolling_select import FINAL_YEAR, ROLLING_YEARS
from main_model.significance import holm
from project import load_config, path

DAY = 1 / 252
BENCH = ["naive", "har", "garch"]
DECIDE = ["naive", "har", "garch"]
NETS = ["heston", "free"]
ARMS = ["k3v_raw", "k3v_scaled"]
LABELS = {"k3v_raw": "K3v raw", "k3v_scaled": "K3v x train ratio", "naive": "naive 22-day", "har": "HAR-RV",
          "garch": "GARCH(1,1)", "heston": "neural Heston", "free": "network, free heads"}


def out(cfg, name):
    f = path(cfg, "results_dir", "curve", "vol_test", name)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def fit_end_of(year):
    return year - 2


class K3vForecaster:
    def __init__(self, cfg, fit_end: int, horizons):
        nb, reg = km.SPECS[kr.SPEC]
        self.p = km.unpack(np.load(kr.out(cfg, f"theta_{kr.SPEC}_fit{fit_end}.npy")), nb, reg)
        info = json.load(open(kr.out(cfg, f"fit{fit_end}.json")))
        st = pd.read_csv(kr.out(cfg, f"states_{kr.SPEC}_fit{fit_end}.csv"), index_col=0, parse_dates=True)
        self.pstress = st["p_stress"].dropna()
        self.rv = v2.front_realised_vol(cfg) / info["rv_median"]
        self.H = list(horizons)
        p = self.p
        kap, Sig = p["kap"], p["Sig"]
        self.W = np.array([[Sig[i, j] * _g(kap[i] + kap[j], DAY) for j in range(3)] for i in range(3)])
        self.G = np.exp(-kap * DAY)
        P = p["Ptr"]
        lam = P[0, 0] + P[1, 1] - 1                                   # second eigenvalue of the weekly chain
        self.pi_inf = np.array([1 - P[1, 1], 1 - P[0, 0]]) / (2 - P[0, 0] - P[1, 1])
        self.lam = lam

    def forecast(self, t: pd.Timestamp) -> np.ndarray:
        p = self.p
        w = self.pstress.index[self.pstress.index <= t]
        rvt = self.rv.loc[:t].dropna()
        if len(w) == 0 or len(rvt) == 0:
            return np.full(len(self.H), np.nan)
        pi1 = float(self.pstress.loc[w[-1]])
        r = float(np.clip(rvt.iloc[-1], 0.2, 8.0))
        s = r ** p["beta"]
        Q = self.W * np.outer(s, s)
        tau = max((kc.nearby_expiries(t, 1)[0] - t).days, 0) / 365.25
        Hv = np.exp(-p["kap"] * tau)
        out_ = []
        for h in self.H:
            tot = 0.0
            for k in range(1, h + 1):
                a = self.G ** (h - k)
                v = (Hv * a) @ Q @ (Hv * a)
                p1 = self.pi_inf[1] + (pi1 - self.pi_inf[1]) * self.lam ** (k / 5)   # P(stress) at step k
                tot += v * ((1 - p1) * p["h"][0] + p1 * p["h"][1])
            out_.append(tot)
        return np.array(out_)


def train_ratio(cfg, fc: K3vForecaster, train_end: str) -> float:
    """mean RV(t, 5) / mean K3v forecast(t, 5) over training origins (t + 5 <= train_end)."""
    lv = load_levels(cfg)[cfg["data"]["target"]].astype(float)
    r = np.log(lv).diff()
    rv5 = (r ** 2).rolling(5).sum().shift(-5)
    ok_dates = lv.index[(lv.index <= train_end)][:-5]
    ok_dates = ok_dates[np.isfinite(rv5.reindex(ok_dates).to_numpy())]
    j = fc.H.index(5)
    f = np.array([fc.forecast(t)[j] for t in ok_dates])
    m = np.isfinite(f)
    return float(rv5.reindex(ok_dates).to_numpy()[m].mean() / f[m].mean())


def main():
    cfg = load_config()
    periods = [(str(y), False, y) for y in ROLLING_YEARS] + [(f"{FINAL_YEAR} (seen)", True, FINAL_YEAR)]
    models = ARMS + BENCH + NETS
    cache, ratios = {}, {}
    by_year, parts = [], {}
    for name, seen, year in periods:
        P = load_year(cfg, DEFAULT_CANDIDATE, year, [0, 1, 2])
        e = fit_end_of(year)
        if e not in cache:
            fc = K3vForecaster(cfg, e, P["H"])
            train_end = f"{year - 2}-12-31"
            ratios[e] = train_ratio(cfg, fc, train_end)
            cache[e] = fc
            print(f"fit{e}: train ratio RV / K3v = {ratios[e]:.3f}", flush=True)
        fc = cache[e]
        raw = np.array([fc.forecast(t) for t in P["dates"]])
        P["F"]["k3v_raw"], P["F"]["k3v_scaled"] = raw, raw * ratios[e]
        for j, h in enumerate(P["H"]):
            ok = np.isfinite(P["rv"][:, j])
            row = {"period": name, "seen": seen, "horizon": h}
            for k in models:
                f = P["F"][k][:, j]
                m = ok & np.isfinite(f)
                row[f"QLIKE {k}"] = float(np.mean(qlike(P["rv"][m, j], f[m], P["floor"] * h))) if m.any() else np.nan
                row[f"n {k}"] = int(m.sum())
            by_year.append(row)
            if not seen:
                parts.setdefault(h, []).append({k: qlike(P["rv"][ok, j], P["F"][k][ok, j], P["floor"] * h) for k in models})
    by_year = pd.DataFrame(by_year)
    clean = by_year[~by_year.seen]
    rows = []
    for h, pp in parts.items():
        L = {k: np.concatenate([p[k] for p in pp]) for k in models}
        ch = clean[clean.horizon == h]
        for k in models:
            r = {"horizon": h, "model": LABELS[k], "key": k, "QLIKE": float(np.nanmean(L[k]))}
            if k != "k3v_scaled":
                m = np.isfinite(L[k]) & np.isfinite(L["k3v_scaled"])
                r.update({"n": int(m.sum()),
                          "k3v_scaled vs this %": 100 * (L["k3v_scaled"][m].mean() / L[k][m].mean() - 1),
                          "years k3v_scaled better": int((ch["QLIKE k3v_scaled"] < ch[f"QLIKE {k}"]).sum()),
                          "years": len(ch), "p DM": dm_loss(L["k3v_scaled"][m], L[k][m], h)})
            rows.append(r)
    pooled = pd.DataFrame(rows)
    dec = pooled.key.isin(DECIDE)
    pooled.loc[dec, "p_holm DM"] = holm(pooled.loc[dec, "p DM"].values)
    pooled["k3v_scaled beats this"] = (dec & (pooled["years k3v_scaled better"] > pooled["years"] / 2)
                                       & (pooled["k3v_scaled vs this %"] < 0) & (pooled["p_holm DM"] < 0.05))
    pooled = pooled.sort_values(["horizon", "QLIKE"])
    by_year.to_csv(out(cfg, "by_year.csv"), index=False)
    pooled.to_csv(out(cfg, "pooled.csv"), index=False)
    pcols = ["horizon", "model", "QLIKE", "k3v_scaled vs this %", "years k3v_scaled better", "p DM", "p_holm DM",
             "k3v_scaled beats this"]
    with open(out(cfg, "summary.md"), "w") as fh:
        fh.write("# K3v as a volatility forecaster (test A)\n\nQLIKE, lower is better. Origins and "
                 "benchmarks of main_model/heston_experiments.py (naive, HAR, GARCH; networks: encoder "
                 f"{DEFAULT_CANDIDATE}); K3v parameters refitted per period "
                 "(kim_rolling.py, fit 2000-01 .. Y-2). Plan fixed in input_models/curve/kim_vol_test.py "
                 "before running. 'k3v_scaled vs this %' < 0: K3v (scaled) is better than that model. "
                 f"Training-period ratios RV / K3v: { {k: round(v, 3) for k, v in ratios.items()} }.\n\n"
                 f"## Pooled over the rolling years {ROLLING_YEARS[0]}-{ROLLING_YEARS[-1]}\n\n" + pooled[pcols].round(4).to_markdown(index=False)
                 + f"\n\n## By year ({FINAL_YEAR} seen, not used to decide)\n\n"
                 + by_year[["period", "horizon"] + [f"QLIKE {k}" for k in models]].round(4).to_markdown(index=False)
                 + "\n")
    pd.set_option("display.width", 250)
    print(pooled[pcols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
