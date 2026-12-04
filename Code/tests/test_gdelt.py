"""Leakage and alignment checks for the GDELT-enhanced GRU. Run from Code/: python -m pytest tests/test_gdelt.py -q"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oilfc.gdelt import NEWS_FEATURES, build_gdelt_datasets, feature_frame, flag_valid, load_daily, load_market, \
    news_on_calendar, row_of_day
import os

from oilfc.utils import CODE_DIR, load_config

# GDELT_CONFIG=gdelt_attention_config.yaml runs the same checks for the attention-only experiment
CFG = load_config(CODE_DIR / os.environ.get("GDELT_CONFIG", "gdelt_config.yaml"))


@pytest.fixture(scope="module")
def data():
    lv = load_market(CFG)
    daily = load_daily(CFG)
    return lv, daily


def features(lv, daily):
    return news_on_calendar(flag_valid(daily, CFG), lv.index, CFG)


def test_row_mapping_lags_one_day_and_pools_weekend():
    cal = pd.DatetimeIndex(["2024-06-06", "2024-06-07", "2024-06-10"])     # Thu, Fri, Mon
    days = pd.DatetimeIndex(["2024-06-06", "2024-06-07", "2024-06-08", "2024-06-09", "2024-06-10"])
    # Thu news first used Fri; Fri/Sat/Sun news first used Mon; Mon news not before Tue
    assert list(row_of_day(days, cal)) == [1, 2, 2, 2, 3]
    assert all(cal[r] > d for d, r in zip(days, row_of_day(days, cal)) if r < len(cal))


@pytest.mark.parametrize("t0", ["2019-06-14", "2022-03-08", "2024-11-01"])
def test_no_future_gdelt_in_past_rows(data, t0):
    """Changing every GDELT value on or after day t0 must not change any row dated <= t0."""
    lv, daily = data
    t0 = pd.Timestamp(t0)
    rng = np.random.default_rng(0)
    pert = daily.astype(float)
    after = pert.index >= t0
    pert.loc[after, ["articles", "total", "tone"]] = (
        pert.loc[after, ["articles", "total", "tone"]].values * rng.uniform(0.2, 3.0, (after.sum(), 3)))
    a, b = features(lv, daily), features(lv, pert)
    rows = a.index <= t0
    pd.testing.assert_frame_equal(a.loc[rows], b.loc[rows])
    assert not a.loc[a.index > t0 + pd.Timedelta(days=7), NEWS_FEATURES].equals(
        b.loc[b.index > t0 + pd.Timedelta(days=7), NEWS_FEATURES])


def test_outage_flag_uses_past_only(data):
    lv, daily = data
    t0 = pd.Timestamp("2021-05-03")
    pert = daily.astype(float)
    pert.loc[pert.index > t0, "total"] *= 50
    va, vb = flag_valid(daily, CFG)["valid"], flag_valid(pert, CFG)["valid"]
    pd.testing.assert_series_equal(va.loc[:t0], vb.loc[:t0])


@pytest.mark.parametrize("h", [1, 5, 20])
def test_datasets(data, h):
    lv, daily = data
    news = features(lv, daily)
    feats = feature_frame(lv, news)
    cols = CFG["configs"]["price_news"]
    prep = build_gdelt_datasets(CFG, lv, feats, cols, h)
    po = build_gdelt_datasets(CFG, lv, feats, CFG["configs"]["price_only"], h)
    s = CFG["split"]
    tr, va, te = prep.splits["train"], prep.splits["val"], prep.splits["test"]
    assert tr.target_dates.max() <= pd.Timestamp(s["train_end"])
    assert va.target_dates.min() > pd.Timestamp(s["train_end"]) and va.target_dates.max() <= pd.Timestamp(s["val_end"])
    assert te.target_dates.min() > pd.Timestamp(s["val_end"]) and te.target_dates.max() <= pd.Timestamp(s["test_end"])
    # first window starts on or after the first day with lagged news
    L = CFG["framing"]["lookback"]
    first_row = lv.index.get_loc(tr.origin_dates.min()) - L + 1
    assert lv.index[first_row] >= pd.Timestamp(s["first_origin"])
    # identical samples in both configurations, and identical price column
    for k in prep.splits:
        assert prep.splits[k].origin_dates.equals(po.splits[k].origin_dates)
        np.testing.assert_allclose(prep.splits[k].X[:, :, 0], po.splits[k].X[:, :, 0])
    # nothing within the lookback window or the target touches the interpolated 2020-04-20 price
    bad = pd.Timestamp("2020-04-20")
    i_bad = lv.index.get_loc(bad)
    for sp in (tr, va):
        oi = np.array([lv.index.get_loc(d) for d in sp.origin_dates])
        assert not np.any((oi - L + 1 <= i_bad + 1) & (oi + h >= i_bad))
    # scalers use training rows only: perturbing test-period inputs leaves training windows unchanged
    f2 = feats.copy()
    f2.loc[f2.index > pd.Timestamp(s["val_end"]), cols] *= 3.0
    prep2 = build_gdelt_datasets(CFG, lv, f2, cols, h)
    np.testing.assert_allclose(prep2.splits["train"].X, tr.X)
    # the target is the realised h-step log return
    np.testing.assert_allclose(np.log(te.true_price / te.base_price), te.y_raw, rtol=1e-10)
