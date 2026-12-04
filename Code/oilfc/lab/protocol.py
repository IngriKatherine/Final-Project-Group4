"""Rolling-origin protocol shared by every candidate.

For evaluation year Y (validation years for selection, final years for the examined periods):
  * training samples: target date in [train_start, end of Y-2]
  * inner validation (early stopping, ridge alpha, xgb trees): target date in Y-1
  * forecasts: every origin whose target date falls in Y
Samples are assigned by TARGET date, so no target used for fitting lies in Y. Scalers use
training rows only. Origins whose window or target touches the interpolated 2020-04-20 price are
removed from training and inner validation (oilfc.cra_data.loss_mask); evaluation drops origins
whose base or target price is the interpolated one (oilfc.lab.evaluate).
Sequence models predict all horizons with one network (sample kept if the longest target is in
the period). Hybrid models add a recurrent correction to an economic anchor: the anchor is a tabular
candidate refitted on exactly its own rows for the same year, so an inactive network returns the anchor's
forecasts; the trained network is kept only if it beats the anchor on the inner validation year.
Feature names may contain "{h}" (one column per horizon). Period options (lab_config.yaml,
protocol.period_options) can move train_start and map feature names (e.g. basis_y -> basis_spot).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..cra_data import loss_mask
from ..train import _loss_fn, evaluate_loss, predict, train_model
from ..utils import set_seed
from .models import CLIP_SD, TensorBatches, build_sequence, fit_tabular

SEQUENCE_MODELS = {"gru", "lstm", "hybrid"}
INTERP_EXCLUSION_ROWS = 31


def _mapped(col: str, fmap: dict | None) -> str:
    for a, b in (fmap or {}).items():
        if col == a or col.startswith(a + "_"):
            return b + col[len(a):]
    return col


def feature_list(cfg: dict, cand: dict, h: int | None = None, fmap: dict | None = None) -> list[str]:
    """Columns of the candidate's groups; "{h}" columns give the one for horizon h (all horizons if None)."""
    cols = []
    for g in cand["groups"]:
        for c in cfg["feature_groups"][g]:
            names = ([c.format(h=h)] if h is not None else [c.format(h=k) for k in cfg["protocol"]["horizons"]]) \
                if "{h}" in c else [c]
            cols += [n for n in (_mapped(c_, fmap) for c_ in names) if n not in cols]
    return cols


def target_frame(store: pd.DataFrame, horizons) -> dict:
    lp = np.log(store["WTI"])
    out = {}
    for h in horizons:
        out[h] = {"y": (lp.shift(-h) - lp).values,
                  "tdate": pd.Series(store.index, index=store.index).shift(-h).values,
                  "ok": loss_mask(store, h, INTERP_EXCLUSION_ROWS)}
    return out


def years_bounds(Y: int):
    return pd.Timestamp(f"{Y - 2}-12-31"), pd.Timestamp(f"{Y - 1}-01-01"), pd.Timestamp(f"{Y - 1}-12-31")


def _rows(store, tgt, h, idx_mask, Y, train_start, train_years=None):
    t = pd.DatetimeIndex(tgt[h]["tdate"])
    train_end, v0, v1 = years_bounds(Y)
    if train_years:                                   # rolling window instead of expanding
        train_start = max(train_start, pd.Timestamp(f"{Y - 1 - train_years}-01-01"))
    have = ~np.isnan(tgt[h]["y"]) & idx_mask
    tr = have & (t >= train_start) & (t <= train_end) & tgt[h]["ok"]
    va = have & (t >= v0) & (t <= v1) & tgt[h]["ok"]
    ev = have & (t.year == Y)
    return tr, va, ev


def _out(store, tgt, h, rows, pred, name, seed, Y):
    i = np.flatnonzero(rows)
    px = store["WTI"].values
    return pd.DataFrame({"candidate": name, "seed": seed, "year": Y, "h": h, "origin": store.index[i],
                         "target_date": tgt[h]["tdate"][i], "base_price": px[i],
                         "true_price": px[i] * np.exp(tgt[h]["y"][i]), "pred": pred})


# -----------------------------------------------------------------------------
def fit_tabular_year(cfg, store, cand, tgt, Y, h, opts):
    """One tabular refit for evaluation year Y and horizon h: (predict function, X, usable rows, eval rows)."""
    p = cfg["protocol"]
    X = store[feature_list(cfg, cand, h, opts.get("feature_map"))].values
    feat_ok = ~np.isnan(X).any(1)
    tr, va, ev = _rows(store, tgt, h, feat_ok, Y, pd.Timestamp(opts.get("train_start", p["train_start"])),
                       cand.get("params", {}).get("train_years"))
    if ev.sum() == 0 or va.sum() == 0:
        return None
    y = tgt[h]["y"]
    prm = {k: v for k, v in cand.get("params", {}).items() if k != "train_years"}
    f, _ = fit_tabular(cand["model"], X[tr], y[tr], X[va], y[va], prm)
    return f, X, feat_ok, ev


def run_tabular(cfg, store, name, cand, years, opts) -> pd.DataFrame:
    tgt = target_frame(store, cfg["protocol"]["horizons"])
    out = []
    for Y in years:
        for h in cfg["protocol"]["horizons"]:
            fit = fit_tabular_year(cfg, store, cand, tgt, Y, h, opts)
            if fit is not None:
                f, X, _, ev = fit
                out.append(_out(store, tgt, h, ev, f(X[ev]), name, 0, Y))
    return pd.concat(out, ignore_index=True)


def anchor_forecasts(cfg, store, cand, tgt, Y, opts) -> np.ndarray:
    """(rows, horizons) forecasts of the anchor candidate refitted for year Y (NaN where it has no inputs)."""
    a = cfg["candidates"][cand["params"]["anchor"]]
    a = dict(a, params={"zero_mean": cand["params"].get("zero_mean", False), **a.get("params", {})})
    H = cfg["protocol"]["horizons"]
    A = np.full((len(store), len(H)), np.nan)
    for j, h in enumerate(H):
        f, X, ok, _ = fit_tabular_year(cfg, store, a, tgt, Y, h, opts)
        A[ok, j] = f(X[ok])
    return A


def run_sequence(cfg, store, name, cand, years, device, opts, save_dir=None) -> pd.DataFrame:
    p, L, H = cfg["protocol"], cfg["protocol"]["lookback"], cfg["protocol"]["horizons"]
    hmax = max(H)
    params = cand.get("params", {})
    hybrid = cand["model"] == "hybrid"
    cols = feature_list(cfg, cand, fmap=opts.get("feature_map"))
    F = store[cols].values.astype(np.float64)
    tgt = target_frame(store, H)
    start = pd.Timestamp(opts.get("train_start", p["train_start"]))
    idx_ok = np.arange(len(store)) >= L - 1 + store.index.searchsorted(start - pd.Timedelta(days=120))
    Y_all = np.column_stack([tgt[h]["y"] for h in H])
    out = []
    for Y in years:
        idx_y = idx_ok
        if hybrid:
            A = anchor_forecasts(cfg, store, cand, tgt, Y, opts)
            idx_y = idx_ok & ~np.isnan(A).any(1)
        tr, va, _ = _rows(store, tgt, hmax, idx_y, Y, start)
        tr &= ~np.isnan(Y_all).any(1)
        va &= ~np.isnan(Y_all).any(1)
        train_end = years_bounds(Y)[0]
        fit_rows = (store.index <= train_end) & (store.index >= start - pd.Timedelta(days=120))
        mu, sd = np.nanmean(F[fit_rows], 0), np.nanstd(F[fit_rows], 0) + 1e-12
        Z = np.clip(np.nan_to_num((F - mu) / sd), -CLIP_SD, CLIP_SD).astype(np.float32)
        ym, ys = Y_all[tr].mean(0), Y_all[tr].std(0) + 1e-12
        if params.get("zero_mean"):
            ym[:] = 0.0                                                     # no drift (RW anchor)
        Ys = ((Y_all - ym) / ys).astype(np.float32)
        if hybrid:                                                          # anchor rides along as extra channels
            Z = np.concatenate([Z, np.nan_to_num((A - ym) / ys).astype(np.float32)], 1)
        win = lambda rows: np.stack([Z[i - L + 1: i + 1] for i in np.flatnonzero(rows)])
        ev_any = np.zeros(len(store), bool)
        for h in H:
            ev_any |= _rows(store, tgt, h, idx_y, Y, start)[2]
        Xtr, Xva = (torch.from_numpy(win(m)).to(device) for m in (tr, va))
        Xev = win(ev_any)                                                   # oilfc.train.predict takes numpy
        ytr, yva = (torch.from_numpy(Ys[m]).to(device) for m in (tr, va))
        ev_idx = np.flatnonzero(ev_any)
        for seed in cand.get("seeds", [0]):
            set_seed(seed)
            model = build_sequence(cand["model"], L, len(cols), Ys.shape[1], params)
            val_loader = TensorBatches(Xva, yva, 4096, False)
            if hybrid:                                                      # loss of the anchor alone
                init_val = evaluate_loss(model.to(device), val_loader, _loss_fn(cfg["training"]["loss"]), device)
            model, hist = train_model(model, TensorBatches(Xtr, ytr, cfg["training"]["batch_size"], True, seed),
                                      val_loader, cfg, device, verbose=False)
            kept = not hybrid or hist["best_val_loss"] < init_val - 1e-6
            pr = predict(model, Xev, device, batch_size=4096) * ys + ym if kept else A[ev_idx]
            for j, h in enumerate(H):
                ev_h = _rows(store, tgt, h, idx_y, Y, start)[2]
                keep = ev_h[ev_idx]
                out.append(_out(store, tgt, h, ev_h, pr[keep, j], name, seed, Y))
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "kept": kept, "features": cols, "input_mu": mu,
                            "input_sd": sd, "target_scale": ys, "target_mean": ym, "params": params, "year": Y},
                           save_dir / f"{Y}_s{seed}.pt")
            note = "" if not hybrid else (" kept" if kept else f" reverted to anchor (anchor val {init_val:.4f})")
            print(f"  {name} {Y} seed {seed}: {hist['epochs_run']} epochs, val {hist['best_val_loss']:.4f}, "
                  f"{hist['train_seconds']:.0f}s{note}", flush=True)
    return pd.concat(out, ignore_index=True)


def run_candidate(cfg, store, name, cand, years, device=None, period="val", save_dir=None) -> pd.DataFrame:
    cand = dict(cand, params={"zero_mean": cfg["protocol"].get("zero_mean", False), **cand.get("params", {})})
    opts = cfg["protocol"].get("period_options", {}).get(period, {})
    if cand["model"] in SEQUENCE_MODELS:
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return run_sequence(cfg, store, name, cand, years, device, opts, save_dir)
    return run_tabular(cfg, store, name, cand, years, opts)
