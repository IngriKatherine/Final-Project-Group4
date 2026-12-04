"""Leakage checks for the forecasting lab. Run from Code/: python -m pytest tests/test_lab.py -q"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from oilfc.lab.data import DECOMP_WINDOW, _emd_window, _vmd_window, build_store, load_raw, load_store
from oilfc.lab.protocol import _rows, run_candidate, target_frame, years_bounds
from oilfc.utils import CODE_DIR, load_config

CFG = load_config(CODE_DIR / "lab_config.yaml")


@pytest.fixture(scope="module")
def raw():
    return load_raw(CFG)


@pytest.fixture(scope="module")
def store():
    return load_store(CFG)


def _truncate(raw, t0):
    out = {"fred": raw["fred"].loc[:t0], "yahoo": raw["yahoo"].loc[:t0],
           "eia": {k: v.loc[:t0] for k, v in raw["eia"].items()}, "sentiment": raw["sentiment"].loc[:t0]}
    out["fred"].loc[:, "IGREA"] = raw["fred"]["IGREA"].loc[:t0]
    return out


@pytest.mark.parametrize("t0", ["2008-09-15", "2016-02-11", "2022-03-08"])
def test_features_use_only_data_dated_up_to_origin(raw, t0):
    """Store built from raw data cut at t0 equals the full store on every row <= t0."""
    full = build_store(CFG, raw, decompositions=False)
    cut = build_store(CFG, _truncate(raw, pd.Timestamp(t0)), decompositions=False)
    rows = cut.index
    pd.testing.assert_frame_equal(full.loc[rows], cut, check_freq=False)


def test_publication_lags(raw):
    full = build_store(CFG, raw, decompositions=False)
    # EIA stocks: week ending W must not reach a row before W + 7
    W = pd.Timestamp("2019-03-08")
    r2 = dict(raw, eia=dict(raw["eia"], STOCKS=raw["eia"]["STOCKS"].where(raw["eia"]["STOCKS"].index < W, 1.0)))
    b = build_store(CFG, r2, decompositions=False)
    early = full.index < W + pd.Timedelta(days=7)
    pd.testing.assert_series_equal(full.loc[early, "inv_chg4"], b.loc[early, "inv_chg4"])
    # IGREA for month M only from M+3
    M = pd.Timestamp("2015-06-01")
    f2 = raw["fred"].copy()
    f2.loc[f2.index >= M, "IGREA"] += 50
    c = build_store(CFG, dict(raw, fred=f2), decompositions=False)
    early = full.index < M + pd.DateOffset(months=3)
    pd.testing.assert_series_equal(full.loc[early, "igrea"], c.loc[early, "igrea"])
    assert not full.loc[~early, "igrea"].equals(c.loc[~early, "igrea"])


@pytest.mark.parametrize("t", ["2005-03-01", "2014-11-28", "2021-06-15"])
def test_decompositions_use_trailing_window_only(store, t):
    lp = np.log(store["WTI"])
    i = store.index.get_loc(pd.Timestamp(t))
    win = lp.values[i - DECOMP_WINDOW + 1: i + 1]
    np.testing.assert_allclose(_vmd_window(win), store.iloc[i][[f"vmd{k}" for k in range(1, 6)] + ["dvmd1", "dvmd2", "dvmd3"]].values.astype(float), atol=1e-9)
    np.testing.assert_allclose(_emd_window(win), store.iloc[i][["emd1", "emd2", "emd3", "emd_res_gap"]].values.astype(float), atol=1e-9)


def test_split_rows(store):
    tgt = target_frame(store, [1, 5, 20])
    for Y in (2014, 2020):
        for h in (1, 5, 20):
            tr, va, ev = _rows(store, tgt, h, np.ones(len(store), bool), Y, pd.Timestamp("2000-01-01"))
            t = pd.DatetimeIndex(tgt[h]["tdate"])
            assert t[tr].max() <= years_bounds(Y)[0]
            assert (t[va].year == Y - 1).all() and (t[ev].year == Y).all()


@pytest.mark.parametrize("name", ["ridge_market", "dlinear_price"])
def test_forecasts_ignore_future_prices(store, name):
    """Perturbing every price after mid-2015 leaves forecasts made before then unchanged."""
    t0 = pd.Timestamp("2015-06-30")
    s2 = store.copy()
    rng = np.random.default_rng(0)
    after = s2.index > t0
    s2.loc[after, "WTI"] *= np.exp(rng.normal(0, 0.05, after.sum()))
    cand = dict(CFG["candidates"][name], seeds=[0])
    cfg = dict(CFG, training=dict(CFG["training"], max_epochs=3))
    dev = torch.device("cpu")
    a = run_candidate(cfg, store, name, cand, [2015], dev)
    b = run_candidate(cfg, s2, name, cand, [2015], dev)
    ka, kb = a[a.origin <= t0], b[b.origin <= t0]
    np.testing.assert_allclose(ka["pred"].values, kb["pred"].values, rtol=1e-5, atol=1e-7)
