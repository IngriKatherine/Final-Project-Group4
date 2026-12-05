"""Leakage, consistency and reproducibility tests for futures_basis/.   Run from Code/:  python -m pytest tests -q"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import torch

from futures_basis.data import build_frame, load_futures, make_targets
from futures_basis.models import lstm_forecasts
from futures_basis.run import SPLITS, main_model_forecasts, origins, ridge_forecasts
from main_model.data import _block, load_levels
from project import load_config, path

CUT = pd.Timestamp("2026-06-30")         # a date inside the test year


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def raw(cfg):
    return load_levels(cfg), load_futures(cfg)


def perturbed(raw, cfg, after=CUT):
    """Spot and futures multiplied by 1.5 after `after`: nothing dated <= `after` may change."""
    levels, fut = raw[0].copy(), raw[1].copy()
    levels.loc[levels.index > after, cfg["data"]["target"]] *= 1.5
    fut.loc[fut.index > after] *= 1.5
    return levels, fut


def test_same_origins_and_random_walk_as_main_model(cfg, raw):
    """Same data and split as the main model: the random walk reproduces results/chart_ablation."""
    T = make_targets(build_frame(*raw, cfg), cfg)
    ref = pd.read_csv(path(cfg, "results_dir", "chart_ablation", "metrics.csv"))
    ref = ref[ref.model == "Random walk"].set_index(["split", "horizon"])
    for s in SPLITS:
        for j, h in enumerate(T.horizons):
            r = T.rows(s, j)
            rmse = np.sqrt(np.mean((T.true_price[r, j] - T.price[r]) ** 2))
            assert len(r) == ref.loc[(s, h), "n"]
            assert rmse == pytest.approx(ref.loc[(s, h), "rmse_usd"], abs=1e-9)


def test_targets_never_cross_a_split_boundary(cfg, raw):
    T = make_targets(build_frame(*raw, cfg), cfg)
    for j in range(len(T.horizons)):
        ok = ~np.isnan(T.y[:, j])
        assert (_block(pd.DatetimeIndex(T.target_dates[ok, j]), cfg) == T.block[ok]).all()


def test_futures_enter_with_a_one_day_lag(cfg, raw):
    levels, fut = raw
    d = pd.Timestamp("2015-06-10")
    bumped = fut.copy()
    bumped.loc[d] *= 1.1
    a, b = build_frame(levels, fut, cfg), build_frame(levels, bumped, cfg)
    changed = a.index[~np.isclose(a.basis, b.basis, equal_nan=True)]
    assert changed[0] == a.index[a.index.get_loc(d) + 1]          # first effect: the next business day


def test_features_use_no_future_data(cfg, raw):
    """Truncation: the frame built from data cut at CUT equals the full frame up to CUT."""
    full = build_frame(*raw, cfg)
    cut = build_frame(raw[0].loc[:CUT], raw[1].loc[:CUT], cfg)
    pd.testing.assert_frame_equal(cut, full.loc[:CUT])


def test_ridge_ignores_later_prices(cfg, raw):
    full = build_frame(*raw, cfg)
    alt = build_frame(*perturbed(raw, cfg), cfg)
    T, Ta = make_targets(full, cfg), make_targets(alt, cfg)
    orig = origins(T)
    a, info_a = ridge_forecasts(full, T, cfg, "basis", orig)
    b, info_b = ridge_forecasts(alt, Ta, cfg, "basis", orig)
    assert info_a == info_b                                         # fit and alpha: train + validation only
    np.testing.assert_array_equal(a["val"], b["val"])
    early = T.dates[orig["test"]] <= CUT
    np.testing.assert_array_equal(a["test"][early], b["test"][early])


def test_lstm_ignores_later_prices_and_is_reproducible(cfg, raw):
    small = copy.deepcopy(cfg)
    small["futures_basis"]["lstm"].update(hidden_size=8, max_epochs=2, patience=2, seeds=[0])
    dev = torch.device("cpu")
    full, alt = build_frame(*raw, cfg), build_frame(*perturbed(raw, cfg), cfg)
    run = lambda fr: lstm_forecasts(fr, make_targets(fr, small), ["r1", "basis"], small, dev, log=lambda *_: None)[0]
    a, a2, b = run(full), run(full), run(alt)
    np.testing.assert_array_equal(a["test"], a2["test"])           # same seed, same forecasts
    np.testing.assert_array_equal(a["val"], b["val"])              # scaling and fit use no 2026 data
    T = make_targets(full, small)
    early = T.dates[origins(T)["test"]] <= CUT
    np.testing.assert_array_equal(a["test"][:, early], b["test"][:, early])


def test_saved_results_reproduce(cfg, raw):
    """The committed ridge forecasts and main-model scores are regenerated exactly."""
    out = path(cfg, "results_dir", "futures_basis")
    saved = pd.read_csv(out / "predictions.csv.gz", parse_dates=["origin"])
    metrics = pd.read_csv(out / "metrics.csv").set_index(["split", "model", "horizon"])
    full = build_frame(*raw, cfg)
    T = make_targets(full, cfg)
    orig = origins(T)
    ridge, _ = ridge_forecasts(full, T, cfg, "basis", orig)
    team = main_model_forecasts(cfg, T, orig)["main_no_chart"]
    for s in SPLITS:
        for j, h in enumerate(T.horizons):
            ok = ~np.isnan(T.y[orig[s], j])
            base, true = T.price[orig[s]][ok], T.true_price[orig[s], j][ok]
            got = saved[(saved.split == s) & (saved.model == "ridge_basis") & (saved.horizon == h)]
            np.testing.assert_allclose(got.pred_price, base * np.exp(ridge[s][ok, j]), rtol=1e-12)
            team_rmse = np.sqrt(np.mean((base * np.exp(team[s].mean(0)[ok, j]) - true) ** 2))
            assert team_rmse == pytest.approx(metrics.loc[(s, "main_no_chart", h), "rmse_usd"], rel=1e-12)
