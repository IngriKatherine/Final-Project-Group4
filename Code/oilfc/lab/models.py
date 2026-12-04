"""Model registry for the forecasting lab (active candidates only; see EXPERIMENTS.md for the rest).

Tabular (one model per horizon, features at the origin row):
  futures  no estimation: the front-month futures price is the spot forecast (Alquist & Kilian 2010)
  ridge    standardised linear regression, alpha chosen on the inner validation year
  xgb      gradient-boosted trees, fixed shallow settings, early stopping on the inner validation year
Sequence (one network per refit, window (L, F) -> the three horizons jointly; oilfc.train.train_model):
  gru, lstm  team RNNForecaster (2 x 64, dropout 0.2) with a 3-output head
  hybrid     AnchoredRNN: the ridge anchor forecast times a learned trust gate (Phase B; reused in Phase C)
DLinear, TCN, PatchTST, N-HiTS and the multi-task head were rejected and removed (commit 85444fc); the
Phase B LSTM with economic inputs and the anchored hybrids (residual, trust gate) are in commit 17b10b8.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..models import RNNForecaster

RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
CLIP_SD = 5.0          # standardised inputs are clipped (April 2020 basis and spread outliers)
XGB_PARAMS = dict(n_estimators=1000, learning_rate=0.02, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=20, reg_lambda=1.0, objective="reg:squarederror", tree_method="hist",
                  n_jobs=2, early_stopping_rounds=50)


# -----------------------------------------------------------------------------
# Tabular
# -----------------------------------------------------------------------------
def fit_tabular(kind: str, Xtr, ytr, Xva, yva, params: dict, seed: int = 0):
    """Returns (predict function on unscaled X, info). Inputs are standardised on training rows."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    zm = bool(params.get("zero_mean"))
    ym, ys = (0.0 if zm else ytr.mean()), ytr.std()
    z = lambda X: np.clip((X - mu) / sd, -CLIP_SD, CLIP_SD)
    params = {k: v for k, v in params.items() if k != "zero_mean"}
    if kind == "futures":
        # Alquist & Kilian (2010): the futures price is the forecast; predicted log return = basis
        return (lambda X: X[:, 0]), {}
    if kind == "ridge":
        from sklearn.linear_model import Ridge

        alphas = params.get("alphas", RIDGE_ALPHAS)
        icpt = ym != 0.0 or not zm
        scores = {a: float(np.mean((Ridge(alpha=a, fit_intercept=icpt).fit(z(Xtr), (ytr - ym) / ys).predict(z(Xva)) * ys + ym - yva) ** 2))
                  for a in alphas}
        a = min(scores, key=scores.get)
        m = Ridge(alpha=a, fit_intercept=icpt).fit(z(Xtr), (ytr - ym) / ys)
        return (lambda X: m.predict(z(X)) * ys + ym), {"alpha": a}
    if kind == "xgb":
        import xgboost as xgb

        m = xgb.XGBRegressor(**{**XGB_PARAMS, **params, **({"base_score": 0.0} if zm else {})}, random_state=seed)
        m.fit(z(Xtr), (ytr - ym) / ys, eval_set=[(z(Xva), (yva - ym) / ys)], verbose=False)
        return (lambda X: m.predict(z(X)) * ys + ym), {"trees": int(m.best_iteration) + 1}
    raise ValueError(kind)


# -----------------------------------------------------------------------------
# Sequence model: (B, L, F) -> (B, n_out)
# -----------------------------------------------------------------------------
def build_sequence(kind: str, L: int, F: int, n_out: int, params: dict) -> nn.Module:
    hidden, dropout = params.get("hidden", 64), params.get("dropout", 0.2)
    if kind in ("gru", "lstm"):
        m = RNNForecaster(F, cell=kind, hidden_size=hidden, num_layers=2, dropout=dropout)
        m.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))
        return m
    if kind == "hybrid":
        return AnchoredRNN(F, n_out, params.get("cell", "lstm"), params["mode"], hidden, dropout)
    raise ValueError(f"unknown sequence model {kind!r}")


class AnchoredRNN(nn.Module):
    """Economic anchor + recurrent network (team RNNForecaster body, one output per horizon).

    Input (B, L, F + n_out): the feature window, then the anchor forecast (scaled), repeated along the window.
      residual: anchor + f(window)             the network corrects the anchor
      gate:     (1 + tanh f(window)) * anchor   the network decides how far to trust it (0 to 2 times)
    The output layer starts at zero, so the untrained network returns the anchor exactly.
    """

    def __init__(self, F: int, n_out: int, cell: str, mode: str, hidden: int, dropout: float):
        super().__init__()
        if mode not in ("residual", "gate"):
            raise ValueError(mode)
        self.F, self.mode = F, mode
        self.body = RNNForecaster(F, cell=cell, hidden_size=hidden, num_layers=2, dropout=dropout)
        self.body.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))
        nn.init.zeros_(self.body.head[1].weight)
        nn.init.zeros_(self.body.head[1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        anchor, z = x[:, -1, self.F:], self.body(x[..., :self.F])
        return anchor + z if self.mode == "residual" else (1 + torch.tanh(z)) * anchor


class TensorBatches:
    """GPU-resident mini-batches; reshuffled every epoch when shuffle=True (oilfc.train compatible)."""

    def __init__(self, X: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool, seed: int = 0):
        self.X, self.y, self.bs, self.shuffle = X, y, batch_size, shuffle
        self.g = torch.Generator(device="cpu").manual_seed(seed)

    def __iter__(self):
        n = len(self.X)
        idx = torch.randperm(n, generator=self.g).to(self.X.device) if self.shuffle else torch.arange(n, device=self.X.device)
        for i in range(0, n, self.bs):
            j = idx[i: i + self.bs]
            yield self.X[j], self.y[j]

    def __len__(self):
        return (len(self.X) + self.bs - 1) // self.bs
