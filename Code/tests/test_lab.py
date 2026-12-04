"""Leakage checks for the forecasting lab. Run from Code/: python -m pytest tests/test_lab.py -q"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from oilfc.lab.data import build_store, load_raw, load_store
from oilfc.lab.protocol import _rows, feature_list, run_candidate, target_frame, years_bounds
from oilfc.utils import CODE_DIR, load_config

CFG = load_config(CODE_DIR / "lab_config.yaml")


@pytest.fixture(scope="module")
def raw():
    return load_raw(CFG)


@pytest.fixture(scope="module")
def store():
    return load_store(CFG)


def test_store_matches_saved_features(raw, store):
    pd.testing.assert_frame_equal(build_store(CFG, raw), store, check_freq=False, check_dtype=False)


@pytest.mark.parametrize("t0", ["2008-09-15", "2016-02-11", "2022-03-08", "2025-06-02"])
def test_features_use_only_data_dated_up_to_origin(raw, t0):
    """The store built from raw data cut at t0 equals the full store on every row <= t0."""
    t0 = pd.Timestamp(t0)
    cut = {"fred": raw["fred"].loc[:t0], "yahoo": raw["yahoo"].loc[:t0],
           "eia": {k: v.loc[:t0] for k, v in raw["eia"].items()}}
    a, b = build_store(CFG, raw), build_store(CFG, cut)
    pd.testing.assert_frame_equal(a.loc[b.index], b, check_freq=False)


def test_futures_lagged_one_row(raw):
    """A futures price on day t0 first reaches the row after t0."""
    t0 = pd.Timestamp("2019-05-15")
    y2 = raw["yahoo"].copy()
    y2.loc[t0, "CL1Y"] *= 1.5
    a, b = build_store(CFG, raw), build_store(CFG, dict(raw, yahoo=y2))
    changed = a.index[(a["basis_y"] - b["basis_y"]).abs() > 1e-12]
    assert changed.min() > t0


def test_split_rows(store):
    tgt = target_frame(store, [1, 5, 20])
    for Y in (2006, 2014, 2024):
        for h in (1, 5, 20):
            tr, va, ev = _rows(store, tgt, h, np.ones(len(store), bool), Y, pd.Timestamp("2000-01-01"))
            t = pd.DatetimeIndex(tgt[h]["tdate"])
            assert t[tr].max() <= years_bounds(Y)[0]
            assert (t[va].year == Y - 1).all() and (t[ev].year == Y).all()


def test_pre_period_maps_to_eia_basis():
    fmap = CFG["protocol"]["period_options"]["pre"]["feature_map"]
    assert feature_list(CFG, CFG["candidates"]["ridge_basis_roll8"], fmap) == ["basis_spot"]
    assert feature_list(CFG, CFG["candidates"]["ridge_basis_smooth"], fmap) == ["basis_spot_ma5"]


@pytest.mark.parametrize("name", ["ridge_basis_roll8", "gru_price", "lstm_price", "arima"])
def test_forecasts_ignore_future_prices(store, name):
    """Perturbing every spot and futures price after mid-2015 leaves forecasts made before then unchanged."""
    t0 = pd.Timestamp("2015-06-30")
    s2 = store.copy()
    rng = np.random.default_rng(0)
    after = s2.index > t0
    s2.loc[after, "WTI"] *= np.exp(rng.normal(0, 0.05, after.sum()))
    for c in [c for c in s2.columns if c.startswith("basis")]:          # all basis-derived inputs
        s2.loc[after, c] += rng.normal(0, 0.01, after.sum())
    cand = dict(CFG["candidates"][name], seeds=[0])
    cfg = dict(CFG, training=dict(CFG["training"], max_epochs=3))
    dev = torch.device("cpu")
    a = run_candidate(cfg, store, name, cand, [2015], dev)
    b = run_candidate(cfg, s2, name, cand, [2015], dev)
    ka, kb = a[a.origin <= t0], b[b.origin <= t0]
    np.testing.assert_allclose(ka["pred"].values, kb["pred"].values, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("name", ["ridge_basis_roll8", "arima"])
def test_live_forecast_equals_evaluation(store, name):
    """The frozen forward test forecasts exactly as the evaluated model did at the same origin."""
    o = pd.Timestamp("2018-03-14")
    lcfg = dict(CFG, protocol=dict(CFG["protocol"], period_options={"live": {"live_origin": str(o.date())}}))
    a = run_candidate(lcfg, store, name, dict(CFG["candidates"][name]), [2018], period="live").groupby("h").pred.mean()
    b = run_candidate(CFG, store, name, dict(CFG["candidates"][name]), [2018])
    b = b[b.origin == o].groupby("h").pred.mean()
    np.testing.assert_allclose(a.values, b.reindex(a.index).values, rtol=0, atol=1e-12)
