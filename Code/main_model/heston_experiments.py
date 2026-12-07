"""
Neural Heston: the main model's network with a Heston variance output layer, forecasting the SIZE of
future WTI moves (realised variance) rather than their direction.

Price results show the expected return is close to unforecastable; the size of future moves is not. The
Heston model (Heston 1993) describes the variance of returns as a mean-reverting process,
dv = kappa (theta - v) dt + xi sqrt(v) dW, so the expected variance over the next h days has a closed form:

    E[RV(t, h)] = theta h + (v0 - theta) (1 - exp(-kappa h)) / kappa

The encoder is a rolling_select candidate (default main's best base model, supply_level_layer_tdnn: same
inputs, same long / short memory), with three outputs per origin. Two heads on it:
  heston  (v0, theta, kappa) -> the formula above, all three horizons at once (v0, theta = softplus x s,
          kappa = softplus)
  free    three free outputs: E[RV_h] = softplus(z_h) x s x h
(s = mean daily squared return on the training rows.)

Protocol: main_model/rolling_select.py's walk-forward years. For test year Y = 2019 .. 2025 train to Y-2,
best epoch on Y-1 (lowest validation QLIKE), forecast every origin in Y, satellites off; 2026 (train to
2024, validation 2025, satellites on) is reported but never used to decide. Seeds 0, 1, 2, forecasts averaged.
  Target       RV(t, h) = sum of squared daily WTI log returns over t+1 .. t+h, h = 1, 5, 20, masked where
               the target crosses a split boundary, like the price targets
  Loss         QLIKE: log f + RV / f (Patton 2011), averaged over horizons; otherwise the candidate's
               training settings (optimizer, weight decay, patience, ...)
  Benchmarks   naive (22-day mean squared return x h), HAR (log RV on log 1/5/22-day RV, OLS on the training
               rows), GARCH(1,1) (Gaussian MLE on the training rows), on the same origins
  Decision     heston VERIFIED at a horizon if lower QLIKE than free in a majority of the rolling years and
               Diebold-Mariano on QLIKE vs free, pooled, Holm over the 3 horizons, p < 0.05. Every other
               comparison is reported with Holm over all of them.

Earlier version: the same test on #32's config and years 2019-2024 (branch acarlisle8-queue).

Outputs (Code/results/heston_experiments/): runs/, predictions/, by_year.csv, pooled.csv, summary.md

Usage (from Code/):
    python -u -m main_model.heston_experiments
    python -u -m main_model.heston_experiments --candidate growth_layer_tdnn
    python -u -m main_model.heston_experiments --eval-only
"""
from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from scipy import optimize, stats
from torch import nn
from torch.utils.data import DataLoader

from main_model.data import WindowDataset
from main_model.model import build_model, gamma_cfg, get_device
from main_model.rolling_select import FINAL_YEAR, ROLLING_YEARS, candidate_cfg, year_data
from main_model.significance import _newey_west_var, holm
from main_model.train import make_optimizer
from project import load_config, path, save_json, set_seed

DEFAULT_CANDIDATE = "supply_level_layer_tdnn"
ARMS = {"heston": "neural Heston (term-structure head)", "free": "same network, free variance heads"}
BENCH = ["naive", "har", "garch"]
LABELS = {**ARMS, "naive": "naive 22-day", "har": "HAR-RV", "garch": "GARCH(1,1)"}


def out(cfg: dict, *parts):
    f = path(cfg, "results_dir", "heston_experiments", *parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


# ----------------------------------------------------------------------------------------------
# Targets and data
# ----------------------------------------------------------------------------------------------
def realized_variance(d) -> tuple[np.ndarray, np.ndarray]:
    """r[t] = log(P[t]/P[t-1]); RV[t, j] = sum r[t+1..t+h_j]^2, NaN where the price target is masked."""
    r = np.r_[np.nan, np.diff(np.log(d.price))]
    T = len(r)
    rv = np.full((T, len(d.horizons)), np.nan)
    c = np.r_[0.0, np.cumsum(np.nan_to_num(r[1:] ** 2))]          # c[k] = sum r[1..k]^2
    for j, h in enumerate(d.horizons):
        rv[:-h, j] = c[h:T] - c[:T - h]
    rv[np.isnan(d.y)] = np.nan
    return r, rv


class RVDataset(WindowDataset):
    def __init__(self, data, split, cfg, rv):
        super().__init__(data, split, cfg)
        self.rv = rv.astype(np.float32)

    def __getitem__(self, k):
        xl, xs, im, _ = super().__getitem__(k)
        return xl, xs, im, torch.from_numpy(self.rv[self.idx[k]])


# ----------------------------------------------------------------------------------------------
# The network: main model encoder + variance head
# ----------------------------------------------------------------------------------------------
class VarianceNet(nn.Module):
    def __init__(self, base: nn.Module, arm: str, horizons, scale: float):
        super().__init__()
        self.base, self.arm = base, arm
        self.register_buffer("h", torch.tensor(horizons, dtype=torch.float32))
        self.scale = float(scale)

    def forward(self, xl, xs, im):
        z = self.base(xl, xs, im)                                   # (batch, 3) raw outputs
        sp = nn.functional.softplus
        if self.arm == "free":
            return sp(z) * self.scale * self.h + 1e-12
        v0, theta = sp(z[:, :1]) * self.scale, sp(z[:, 1:2]) * self.scale
        kappa = sp(z[:, 2:3]) + 1e-4
        return theta * self.h + (v0 - theta) * (1 - torch.exp(-kappa * self.h)) / kappa + 1e-12


def qlike_loss(f: torch.Tensor, rv: torch.Tensor) -> torch.Tensor:
    m = ~torch.isnan(rv)
    per = torch.log(f) + torch.nan_to_num(rv) / f
    return (per * m).sum() / m.sum().clamp(min=1)


def dm_loss(l1: np.ndarray, l2: np.ndarray, h: int) -> float:
    """Two-sided Diebold-Mariano p-value on a loss differential (HLN-corrected, Newey-West)."""
    d = l1 - l2
    n, var = len(d), _newey_west_var(d, h)
    if var <= 0:
        return np.nan
    stat = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n) * d.mean() / np.sqrt(var)
    return float(2 * stats.t.sf(abs(stat), df=n - 1))


def qlike(rv, f, floor):
    ratio = np.maximum(rv, floor) / f
    return ratio - np.log(ratio) - 1


def fit_var(c: dict, d, rv, arm: str, seed: int, device, label: str):
    t = c["training"]
    set_seed(seed)
    tr = d.splits["train"]
    scale = float(np.nanmean(rv[tr, 0]))                            # mean daily squared return (train)
    net = VarianceNet(build_model(d, c), arm, d.horizons, scale).to(device)
    opt = make_optimizer(net, t, gamma_cfg(c)["mu_lr_mult"])
    train_dl = DataLoader(RVDataset(d, "train", c, rv), batch_size=t["batch_size"], shuffle=True,
                          generator=torch.Generator().manual_seed(seed))
    val_dl = DataLoader(RVDataset(d, "val", c, rv), batch_size=256)
    best, best_epoch, best_state, history = np.inf, 0, None, []
    for epoch in range(1, t["max_epochs"] + 1):
        net.train()
        losses = []
        for xl, xs, im, y in train_dl:
            xl, xs, im, y = xl.to(device), xs.to(device), im.to(device), y.to(device)
            opt.zero_grad()
            loss = qlike_loss(net(xl, xs, im), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), t["grad_clip"])
            opt.step()
            losses.append(loss.item())
        net.eval()
        with torch.no_grad():
            v = np.mean([qlike_loss(net(xl.to(device), xs.to(device), im.to(device)), y.to(device)).item()
                         for xl, xs, im, y in val_dl])
        history.append({"epoch": epoch, "train_qlike": float(np.mean(losses)), "val_qlike": float(v)})
        if v < best:
            best, best_epoch, best_state = v, epoch, copy.deepcopy(net.state_dict())
        if epoch - best_epoch >= t["patience"]:
            break
    net.load_state_dict(best_state)
    print(f"   {label}: best epoch {best_epoch}, val QLIKE-loss {best:.4f}", flush=True)
    return net, history, best_epoch


@torch.no_grad()
def predict_var(net, d, split, c, rv, device) -> np.ndarray:
    net.eval()
    dl = DataLoader(RVDataset(d, split, c, rv), batch_size=256)
    return torch.cat([net(xl.to(device), xs.to(device), im.to(device)).cpu() for xl, xs, im, _ in dl]).numpy()


# ----------------------------------------------------------------------------------------------
# Benchmarks, estimated on each period's training rows only
# ----------------------------------------------------------------------------------------------
def garch_fit(r: np.ndarray) -> np.ndarray:
    def nll(th):
        mu, w, a, b = th
        if w <= 0 or a < 0 or b < 0 or a + b >= 0.999:
            return 1e10
        s2 = garch_filter(r, mu, w, a, b)
        return 0.5 * np.sum(np.log(2 * np.pi * s2) + (r - mu) ** 2 / s2)
    v = r.var()
    res = optimize.minimize(nll, [r.mean(), 0.05 * v, 0.08, 0.9], method="Nelder-Mead",
                            options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-10})
    return res.x


def garch_filter(r, mu, w, a, b) -> np.ndarray:
    e = r - mu
    s2 = np.empty(len(r))
    s2[0] = e.var()
    for t in range(1, len(r)):
        s2[t] = w + a * e[t - 1] ** 2 + b * s2[t - 1]
    return s2


def benchmarks(d, r: np.ndarray, rv: np.ndarray) -> dict:
    """Variance forecasts (T, n_h) known at each origin."""
    H = np.array(d.horizons, float)
    tr = d.splits["train"]
    first = 1
    rr = np.nan_to_num(r)
    sq = pd.Series(rr ** 2)
    fc = {"naive": sq.rolling(22).mean().to_numpy()[:, None] * H}
    # GARCH(1,1) on training returns, then filtered through every day with fixed parameters
    mu, w, a, b = garch_fit(rr[first:tr[-1] + 1])
    s2 = garch_filter(rr[first:], mu, w, a, b)
    s2_next = np.r_[np.nan, w + a * (rr[first:] - mu) ** 2 + b * s2]          # variance of r[t+1], known at t
    phi, lr = a + b, w / (1 - a - b)
    fc["garch"] = np.column_stack([h * lr + (s2_next - lr) * (phi ** np.arange(h)).sum() for h in d.horizons])
    # HAR on log RV, one OLS per horizon on the training rows
    lag = lambda n: np.log(np.maximum(sq.rolling(n).mean().to_numpy(), 1e-10))
    X = np.column_stack([np.ones(len(r)), lag(1), lag(5), lag(22)])
    har = np.full_like(rv, np.nan)
    floor = np.nanmean(rv[tr, 0]) * 0.01
    for j, h in enumerate(d.horizons):
        yl = np.log(np.maximum(rv[:, j], floor * h))
        ok = np.intersect1d(tr, np.where(np.isfinite(X).all(1) & np.isfinite(yl))[0])
        beta, *_ = np.linalg.lstsq(X[ok], yl[ok], rcond=None)
        resid = yl[ok] - X[ok] @ beta
        har[:, j] = np.exp(X @ beta) * np.mean(np.exp(resid))             # Duan smearing on train
    fc["har"] = har
    return fc


# ----------------------------------------------------------------------------------------------
def run(cfg: dict, cand: str, arm: str, year: int, seed: int, device, force: bool) -> None:
    stem = f"{cand}__{arm}_y{year}_s{seed}"
    jf, pf = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.npz")
    if jf.exists() and pf.exists() and not force:
        return
    c = candidate_cfg(cfg, cand, year)
    d = year_data(c, year)
    r, rv = realized_variance(d)
    t0 = time.time()
    net, history, best_epoch = fit_var(c, d, rv, arm, seed, device, stem)
    ix = d.splits["test"]
    save = {"dates": d.dates[ix].values.astype("datetime64[D]").astype(np.int64), "rv": rv[ix],
            "pred": predict_var(net, d, "test", c, rv, device)}
    if seed == 0 and arm == "heston":
        save.update({k: v[ix] for k, v in benchmarks(d, r, rv).items()})
        with torch.no_grad():                                         # the fitted parameters, for the report
            dl = DataLoader(RVDataset(d, "test", c, rv), batch_size=256)
            z = torch.cat([net.base(xl.to(device), xs.to(device), im.to(device)).cpu() for xl, xs, im, _ in dl])
            sp = nn.functional.softplus
            save["params"] = torch.cat([sp(z[:, :2]) * net.scale, sp(z[:, 2:3]) + 1e-4], 1).numpy()
    np.savez(pf, horizons=np.array(d.horizons), floor=float(np.nanmean(rv[d.splits["train"], 0]) * 0.01), **save)
    save_json({"run": stem, "candidate": cand, "arm": arm, "year": year, "seed": seed, "best_epoch": best_epoch,
               "train_seconds": time.time() - t0, "history": history}, jf)


def load_year(cfg: dict, cand: str, year: int, seeds) -> dict:
    """Seed-averaged network forecasts and the benchmarks of one test year (as kim_vol_test reads them too)."""
    f = lambda arm, s: np.load(out(cfg, "predictions", f"{cand}__{arm}_y{year}_s{s}.npz"))
    ref = f("heston", seeds[0])
    F = {k: ref[k] for k in BENCH}
    for arm in ARMS:
        z = [f(arm, s) for s in seeds]
        for x in z[1:]:
            assert np.array_equal(x["dates"], ref["dates"]), f"{arm} {year}: seeds have different origins"
        F[arm] = np.mean([x["pred"] for x in z], axis=0)
    return {"F": F, "rv": ref["rv"], "dates": pd.to_datetime(ref["dates"], unit="D"),
            "H": [int(h) for h in ref["horizons"]], "floor": float(ref["floor"])}


def evaluate(cfg, cand, years, seeds):
    by_year, pooled_parts = [], {}
    models = [*ARMS, *BENCH]
    for year in [*years, FINAL_YEAR]:
        seen = year == FINAL_YEAR
        P = load_year(cfg, cand, year, seeds)
        for j, h in enumerate(P["H"]):
            ok = np.isfinite(P["rv"][:, j])
            row = {"period": f"{year} (seen)" if seen else str(year), "seen": seen, "horizon": h}
            for k in models:
                f = P["F"][k][:, j]
                m = ok & np.isfinite(f)
                row[f"QLIKE {k}"] = float(np.mean(qlike(P["rv"][m, j], f[m], P["floor"] * h))) if m.any() else np.nan
            by_year.append(row)
            if not seen:
                pooled_parts.setdefault(h, []).append(
                    {k: qlike(P["rv"][ok, j], P["F"][k][ok, j], P["floor"] * h) for k in models})
    by_year = pd.DataFrame(by_year)
    clean = by_year[~by_year.seen]
    rows = []
    for h, parts in pooled_parts.items():
        L = {k: np.concatenate([p[k] for p in parts]) for k in models}
        ch = clean[clean.horizon == h]
        for k in models:
            m = np.isfinite(L[k]) & np.isfinite(L["heston"])
            r = {"horizon": h, "model": LABELS[k], "key": k, "n": int(m.sum()), "QLIKE": float(np.mean(L[k][m]))}
            if k == "heston":
                r.update({"QLIKE vs free %": 100 * (L["heston"].mean() / L["free"].mean() - 1),
                          "p DM vs free": dm_loss(L["heston"], L["free"], h),
                          "years beats free": int((ch["QLIKE heston"] < ch["QLIKE free"]).sum()), "years": len(ch)})
            else:
                r.update({"heston vs this %": 100 * (L["heston"][m].mean() / L[k][m].mean() - 1),
                          "p DM heston vs this": dm_loss(L["heston"][m], L[k][m], h)})
            rows.append(r)
    pooled = pd.DataFrame(rows)
    hm = pooled.key == "heston"
    pooled.loc[hm, "p_holm DM vs free"] = holm(pooled.loc[hm, "p DM vs free"].values)
    pooled["verified"] = hm & (pooled["years beats free"] > pooled["years"] / 2) & (pooled["p_holm DM vs free"] < 0.05)
    other = pooled["p DM heston vs this"].notna()
    pooled.loc[other, "p_holm heston vs this"] = holm(pooled.loc[other, "p DM heston vs this"].values)
    return by_year, pooled.sort_values(["horizon", "QLIKE"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", default=DEFAULT_CANDIDATE, help="rolling_select candidate as the encoder")
    ap.add_argument("--years", nargs="+", type=int, default=ROLLING_YEARS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    if not args.eval_only:
        device = get_device()
        t0 = time.time()
        for year in [*args.years, FINAL_YEAR]:
            for seed in args.seeds:
                for arm in ARMS:
                    run(cfg, args.candidate, arm, year, seed, device, args.force)
            print(f"== {year} done ({(time.time() - t0) / 60:.0f} min)", flush=True)
    by_year, pooled = evaluate(cfg, args.candidate, args.years, args.seeds)
    by_year.to_csv(out(cfg, "by_year.csv"), index=False)
    pooled.to_csv(out(cfg, "pooled.csv"), index=False)
    pcols = ["horizon", "model", "n", "QLIKE", "QLIKE vs free %", "years beats free", "p_holm DM vs free",
             "verified", "heston vs this %", "p_holm heston vs this"]
    with open(out(cfg, "summary.md"), "w") as fh:
        fh.write(f"# Neural Heston\n\nEncoder {args.candidate}. Variance forecasts, QLIKE (lower is better). "
                 f"Seeds {args.seeds}, averaged. Decision on the rolling years {args.years[0]}-{args.years[-1]} "
                 f"(satellites off); {FINAL_YEAR} seen only. 'heston vs this %' < 0: the neural Heston is better "
                 "than that model.\n\n## Pooled over the rolling years\n\n"
                 + pooled[pcols].round(4).to_markdown(index=False) + "\n\n## By year\n\n"
                 + by_year[["period", "horizon"] + [f"QLIKE {k}" for k in [*ARMS, *BENCH]]].round(4)
                 .to_markdown(index=False) + "\n")
    pd.set_option("display.width", 250)
    print(pooled[pcols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
