"""Leakage checks for the fundamentals model and the real-time combination.
Run from Code/: python -m pytest tests/test_hybrid.py -q"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oilfc.hybrid import build_fundamentals, cls_rw_weights, combine, load_gasoline, load_inventories
from oilfc.utils import CODE_DIR, load_config

CFG = load_config(CODE_DIR / "hybrid_config.yaml")


@pytest.fixture(scope="module")
def data():
    lv = pd.read_csv(CODE_DIR / CFG["paths"]["market_levels"], index_col=0, parse_dates=True)
    return lv, load_inventories(CFG), load_gasoline(CFG)


@pytest.mark.parametrize("week", ["2019-03-08", "2023-06-30", "2025-12-26"])
def test_inventory_not_used_before_release(data, week):
    """Stocks for the week ending Friday W (released Wednesday W+5) must not reach rows before W+7."""
    lv, stocks, gas = data
    W = pd.Timestamp(week)
    pert = stocks.copy()
    pert[pert.index >= W] *= 1.5
    a, b = build_fundamentals(CFG, lv, stocks, gas), build_fundamentals(CFG, lv, pert, gas)
    early = a.index < W + pd.Timedelta(days=7)
    pd.testing.assert_frame_equal(a.loc[early], b.loc[early])
    assert not a.loc[~early, "inv_chg4"].equals(b.loc[~early, "inv_chg4"])


@pytest.mark.parametrize("t0", ["2018-10-01", "2022-03-08", "2024-11-01"])
def test_market_series_lagged_one_row(data, t0):
    """Changing Brent, heating oil, gasoline and OVX on day t0 and later leaves rows <= t0 unchanged."""
    lv, stocks, gas = data
    t0 = pd.Timestamp(t0)
    lv2, gas2 = lv.copy(), gas.copy()
    lv2.loc[lv2.index >= t0, ["BRENT", "HEATOIL", "OVX"]] *= 1.3
    gas2[gas2.index >= t0] *= 1.3
    a, b = build_fundamentals(CFG, lv, stocks, gas), build_fundamentals(CFG, lv2, stocks, gas2)
    pd.testing.assert_frame_equal(a.loc[:t0], b.loc[:t0])
    assert not a.loc[a.index > t0, "crack_ho"].equals(b.loc[b.index > t0, "crack_ho"])


def test_no_missing_fundamentals_in_sample(data):
    lv, stocks, gas = data
    f = build_fundamentals(CFG, lv, stocks, gas).loc[CFG["split"]["first_origin"]:]
    assert not f.isna().any().any()


@pytest.mark.parametrize("method", ["cls_rw", "inverse_mse"])
def test_combination_uses_only_realised_outcomes(method):
    """Outcomes and forecasts of samples whose target date is after origin t cannot change the forecast at t."""
    rng = np.random.default_rng(0)
    n, h, k = 600, 20, 4
    cal = pd.bdate_range("2020-01-01", periods=n + h)
    origin, target = cal[:n], cal[h:n + h]
    y, F = rng.normal(0, 1, n), rng.normal(0, 0.3, (n, k))
    ev = np.zeros(n, bool)
    ev[400:] = True
    p1, _ = combine(origin, target, y, F, ev, method, 250, 100)
    i = 450                                               # perturb everything not yet realised at origin i
    late = target > origin[i]
    y2, F2 = y.copy(), F.copy()
    y2[late] += 5.0
    F2[late & (np.arange(n) != i)] += 5.0
    p2, _ = combine(origin, target, y2, F2, ev, method, 250, 100)
    assert p1[i - 400] == pytest.approx(p2[i - 400])


def test_cls_rw_shrinks_to_random_walk_without_signal():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 250)
    F = -0.3 * y[:, None] + rng.normal(0, 0.3, (250, 3))      # members that point the wrong way
    assert np.allclose(cls_rw_weights(y, F), 0.0, atol=1e-8)
    G = 0.5 * y[:, None] + rng.normal(0, 0.1, (250, 2))       # strong signal: weights bounded by 1
    w = cls_rw_weights(y, G)
    assert (w >= 0).all() and w.sum() <= 1 + 1e-9 and w.sum() > 0.5
