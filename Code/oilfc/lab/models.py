"""Model registry for the forecasting lab.

Tabular (one model per horizon, features at the origin row):
  futures  no estimation: the front-month futures price is the spot forecast (Alquist & Kilian 2010)
  ridge  standardised linear regression, alpha chosen on the inner validation year
  xgb    gradient-boosted trees, fixed shallow settings, early stopping on the inner validation year
Sequence (one network per refit, window (L, F) -> the three horizons jointly; trained with
oilfc.train.train_model):
  gru       team RNNForecaster (2 x 64, dropout 0.2) with a 3-output head
  dlinear   Zeng et al. (2023): moving-average trend/remainder split + linear maps
  tcn       Bai, Kolter & Koltun (2018): causal dilated residual convolutions
  patchtst  Nie et al. (2023): channel-independent patches + Transformer encoder (optional RevIN)
  nhits     Challu et al. (2023): MLP blocks on multi-rate pooled inputs with residual backcasts
Multi-task option (any sequence model): extra outputs for the direction of each horizon and the
log realised volatility of the next 20 days; the loss is the MSE over all outputs (Brier loss for
directions), and only the return outputs are used as forecasts.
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
# Sequence models: (B, L, F) -> (B, n_out)
# -----------------------------------------------------------------------------
class RevIN(nn.Module):
    """Per-window, per-channel input normalisation (Kim et al. 2022), inputs only."""

    def forward(self, x):
        return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)


class DLinear(nn.Module):
    def __init__(self, L, F, n_out, kernel=25, **_):
        super().__init__()
        self.pool = nn.AvgPool1d(kernel, stride=1, padding=kernel // 2, count_include_pad=False)
        self.lin_t, self.lin_s = nn.Linear(L * F, n_out), nn.Linear(L * F, n_out)

    def forward(self, x):
        trend = self.pool(x.transpose(1, 2)).transpose(1, 2)
        return self.lin_t(trend.flatten(1)) + self.lin_s((x - trend).flatten(1))


class TCN(nn.Module):
    def __init__(self, L, F, n_out, channels=32, kernel=3, levels=5, dropout=0.2, **_):
        super().__init__()
        self.blocks, c_in = nn.ModuleList(), F
        for i in range(levels):
            d = 2 ** i
            self.blocks.append(nn.ModuleDict({
                "conv1": nn.Conv1d(c_in, channels, kernel, dilation=d), "conv2": nn.Conv1d(channels, channels, kernel, dilation=d),
                "skip": nn.Conv1d(c_in, channels, 1) if c_in != channels else nn.Identity()}))
            c_in = channels
        self.pad = [(kernel - 1) * 2 ** i for i in range(levels)]
        self.drop, self.head = nn.Dropout(dropout), nn.Linear(channels, n_out)

    def forward(self, x):
        h = x.transpose(1, 2)
        for p, b in zip(self.pad, self.blocks):
            o = self.drop(torch.relu(b["conv1"](nn.functional.pad(h, (p, 0)))))   # left padding = causal
            o = self.drop(torch.relu(b["conv2"](nn.functional.pad(o, (p, 0)))))
            h = torch.relu(o + b["skip"](h))
        return self.head(h[:, :, -1])


class PatchTST(nn.Module):
    def __init__(self, L, F, n_out, patch=8, stride=4, d_model=64, heads=4, layers=2, dropout=0.2, revin=False, **_):
        super().__init__()
        self.revin = RevIN() if revin else nn.Identity()
        self.patch, self.stride = patch, stride
        n_p = (L - patch) // stride + 1
        self.embed = nn.Linear(patch, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_p, d_model))
        enc = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(F * n_p * d_model, n_out))
        self.F = F

    def forward(self, x):
        x = self.revin(x)
        B = x.shape[0]
        p = x.transpose(1, 2).unfold(2, self.patch, self.stride)          # (B, F, n_p, patch)
        h = self.embed(p.reshape(B * self.F, -1, self.patch)) + self.pos
        h = self.encoder(h).reshape(B, -1)
        return self.head(h)


class NHiTS(nn.Module):
    def __init__(self, L, F, n_out, pools=(8, 4, 1), hidden=256, dropout=0.2, **_):
        super().__init__()
        self.L, self.pools = L, pools
        self.blocks = nn.ModuleList()
        for k in pools:
            n_in = F * (L // k)
            self.blocks.append(nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                             nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, L + n_out)))

    def forward(self, x):
        resid, out = x.clone(), 0.0
        for k, blk in zip(self.pools, self.blocks):
            pooled = nn.functional.max_pool1d(resid.transpose(1, 2), k, k) if k > 1 else resid.transpose(1, 2)
            o = blk(pooled.flatten(1))
            back, fc = o[:, : self.L], o[:, self.L:]
            resid = resid.clone()
            resid[:, :, 0] = resid[:, :, 0] - back          # backcast on the WTI return channel
            out = out + fc
        return out


def build_sequence(kind: str, L: int, F: int, n_out: int, params: dict) -> nn.Module:
    if kind == "gru":
        m = RNNForecaster(F, cell="gru", hidden_size=params.get("hidden", 64), num_layers=2, dropout=0.2)
        m.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(params.get("hidden", 64), n_out))
        return m
    cls = {"dlinear": DLinear, "tcn": TCN, "patchtst": PatchTST, "nhits": NHiTS}[kind]
    return cls(L, F, n_out, **{k: v for k, v in params.items() if k not in ("multitask", "zero_mean")})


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
