"""Benchmarks for the GDELT-enhanced GRU, on exactly the same samples as the GRUs.

* ARIMA : the team's rolling ARIMA from 03_baselines.py (order and refit frequency from
          config.yaml), on WTI log prices from the same first day as the GRUs (2017-01-03).
          As in the team's pipeline it is re-estimated every `refit_every` origins during the
          test period, which the fixed-weight GRUs are not (an advantage to ARIMA).
* Ridge : linear model on the flattened 30-day window of the same scaled inputs.
          alpha chosen from a fixed 3-value grid on the 2022 validation year.
* XGBoost: gradient-boosted trees on the same flattened window, fixed settings,
          early stopping on the 2022 validation year.

Ridge and XGBoost predict the same scaled h-step log return as the GRUs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .gdelt import GPrepared
from .utils import import_script

RIDGE_ALPHAS = [1.0, 10.0, 100.0]
XGB_PARAMS = dict(n_estimators=2000, learning_rate=0.03, max_depth=3, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                  objective="reg:squarederror", tree_method="hist", n_jobs=2,
                  early_stopping_rounds=100)


def flat(X: np.ndarray) -> np.ndarray:
    return X.reshape(len(X), -1)


def fit_ridge(prep: GPrepared):
    from sklearn.linear_model import Ridge

    tr, va = prep.splits["train"], prep.splits["val"]
    scores = {}
    for a in RIDGE_ALPHAS:
        m = Ridge(alpha=a).fit(flat(tr.X), tr.y)
        scores[a] = float(np.mean((m.predict(flat(va.X)) - va.y) ** 2))
    best = min(scores, key=scores.get)
    model = Ridge(alpha=best).fit(flat(tr.X), tr.y)
    return model, {"alpha": best, "val_mse_by_alpha": scores}


def fit_xgb(prep: GPrepared, seed: int):
    import xgboost as xgb

    tr, va = prep.splits["train"], prep.splits["val"]
    model = xgb.XGBRegressor(random_state=seed, **XGB_PARAMS)
    model.fit(flat(tr.X), tr.y, eval_set=[(flat(va.X), va.y)], verbose=False)
    return model, {"best_iteration": int(model.best_iteration),
                   "val_mse": float(np.mean((model.predict(flat(va.X)) - va.y) ** 2))}


def arima_forecasts(lv: pd.DataFrame, origins: pd.DatetimeIndex, first_day: str, order, max_h: int,
                    refit_every: int) -> dict[pd.Timestamp, np.ndarray]:
    """{origin: log-price forecasts for steps 1..max_h}, using data from first_day to the origin only."""
    base = import_script("03_baselines.py")
    logp = np.log(lv["WTI"].loc[pd.Timestamp(first_day):])
    return base.arima_rolling_forecasts(logp, origins, tuple(order), max_h, refit_every)
