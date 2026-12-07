"""
Prediction feedback (NARX-style): the model's own past forecast errors as inputs, trained in two stages.

Stage 1  A first model (the same configuration without feedback) produces OUT-OF-SAMPLE forecasts for
         every origin:
           training years  blocked cross-fitting: the training origins are cut into `folds` contiguous
                           blocks; for each block a model is trained on the other blocks (origins within
                           max(horizons) days of the block are purged, so no training target overlaps the
                           block) and forecasts the block. Early stopping on the validation year as usual.
           val / test      one model trained on all training years.
Stage 2  The second model gets, for each horizon h, the error of the forecast made h days earlier:
             FB_ERR_h{h}[t] = realized[t-h] - forecast[t-h]     (standardised log returns)
         The forecast made at t-h for horizon h targets day t, so its error is known at the close of t:
         errors are always at least h days old, nothing looks ahead. kind: forecast adds the lagged
         forecasts themselves (FB_FC_h{h}[t] = forecast[t-h]); kind: both adds both.
         Days without a stage-1 forecast are 0; values are capped at +-data.input_clip.

The feedback columns are appended to x_long (names FB_*). model.feedback.memory decides how the network
reads them: long = as extra inputs of the long-memory branch (TDNN / LSTM), gamma = through their own
gamma memory branch (main_model/model.py).

Used by main_model/rolling_select.py (stage 1 is cached per base model, year and seed).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from torch.utils.data import DataLoader

from main_model.data import Prepared, WindowDataset
from main_model.model import feedback_cfg, predict


def stage1_predictions(cfg1: dict, data: Prepared, seed: int, device, folds: int, label: str = "") -> np.ndarray:
    """Out-of-sample standardised forecasts (T, n_h) of the stage-1 configuration; NaN = no forecast."""
    from main_model.chart_ablation import fit           # late import: chart_ablation imports train.py

    pred = np.full(data.y.shape, np.nan, np.float32)
    train, hmax = data.splits["train"], max(data.horizons)
    for k, block in enumerate(np.array_split(train, folds)):
        keep = train[(train < block[0] - hmax) | (train > block[-1] + hmax)]
        d = replace(data, splits={**data.splits, "train": keep, "test": block})
        net, _, _ = fit(cfg1, d, seed, device, f"{label} stage1 fold {k + 1}/{folds}")
        pred[block] = predict(net, DataLoader(WindowDataset(d, "test", cfg1), batch_size=256), device)
    net, _, _ = fit(cfg1, data, seed, device, f"{label} stage1 full")
    for s in ("val", "test"):
        ix = data.splits[s]
        pred[ix] = predict(net, DataLoader(WindowDataset(data, s, cfg1), batch_size=256), device)
    return pred


def add_feedback(data: Prepared, pred: np.ndarray, cfg: dict) -> Prepared:
    """A copy of `data` with the lagged feedback columns (FB_*) appended to x_long."""
    if data.target_transform != "growth":
        raise SystemExit("prediction feedback needs a growth target (errors in log returns)")
    kind = feedback_cfg(cfg)["kind"]
    if kind not in ("error", "forecast", "both"):
        raise SystemExit(f"model.feedback.kind must be error, forecast or both, not {kind!r}")
    p = data.price
    y_mean, y_std = np.asarray(data.stats["y_mean"]), np.asarray(data.stats["y_std"])
    cap = cfg["data"].get("input_clip", 5)
    cols, mats = [], []
    for j, h in enumerate(data.horizons):
        realized = np.full(len(p), np.nan)
        realized[:-h] = (np.log(p[h:] / p[:-h]) - y_mean[j]) / y_std[j]        # unmasked: known once t+h is
        lag = lambda v: np.concatenate([np.full(h, np.nan), v[:-h]])           # value of origin t-h at row t
        if kind in ("error", "both"):
            cols.append(f"FB_ERR_h{h}")
            mats.append(lag(realized - pred[:, j]))
        if kind in ("forecast", "both"):
            cols.append(f"FB_FC_h{h}")
            mats.append(lag(pred[:, j].astype(float)))
    x = np.nan_to_num(np.stack(mats, axis=1), nan=0.0)
    if cap is not None:
        x = np.clip(x, -cap, cap)
    return replace(data, x_long=np.concatenate([data.x_long, x.astype(np.float32)], axis=1),
                   long_cols=list(data.long_cols) + cols)
