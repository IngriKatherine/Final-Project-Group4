"""
The two futures-basis models. Both are drift-free: the forecast is zero when the inputs carry no signal,
as for the random walk. (Models that estimate a mean return inherit the 2000s oil boom and lose to the RW.)

  ridge  forecast_h(t) = b_h * clip(z(basis(t)))                 one coefficient per horizon, no intercept
  lstm   2-layer LSTM over the last `lookback` days of (return, basis) -> the 1/5/20-day log returns jointly
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from main_model.train import make_optimizer, masked_loss
from project import set_seed


# -----------------------------------------------------------------------------
# Ridge
# -----------------------------------------------------------------------------
def fit_ridge(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray,
              alphas: list, clip_sd: float):
    """One-feature ridge without intercept on the standardised, clipped input and the target scaled by its
    training standard deviation (not demeaned). Alpha minimises validation MSE. Returns (predict, info)."""
    mu, sd, ys = x_tr.mean(), x_tr.std() + 1e-12, y_tr.std() + 1e-12
    z = lambda x: np.clip((x - mu) / sd, -clip_sd, clip_sd)
    zt, yt = z(x_tr), y_tr / ys
    coef = {a: float(zt @ yt / (zt @ zt + a)) for a in alphas}
    mse = {a: float(np.mean((b * z(x_va) * ys - y_va) ** 2)) for a, b in coef.items()}
    a = min(mse, key=mse.get)
    b = coef[a]
    return (lambda x: b * z(x) * ys), {"alpha": a, "coef_per_sd": b * ys, "x_mean": float(mu), "x_std": float(sd)}


# -----------------------------------------------------------------------------
# Economic LSTM
# -----------------------------------------------------------------------------
class EconomicLSTM(nn.Module):
    def __init__(self, n_features: int, n_horizons: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.rnn = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, n_horizons))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


def windows(Z: np.ndarray, rows: np.ndarray, L: int) -> np.ndarray:
    """(len(rows), L, F): the L rows ending at each origin (inclusive)."""
    return np.stack([Z[i - L + 1: i + 1] for i in rows])


@torch.no_grad()
def _predict(model, X: torch.Tensor, batch: int = 4096) -> np.ndarray:
    model.eval()
    return torch.cat([model(X[i: i + batch]) for i in range(0, len(X), batch)]).cpu().numpy()


def train_lstm(X_tr, Y_tr, X_va, val_score, lc: dict, seed: int, device, log=print):
    """Mini-batch training (main_model.train's masked loss and optimizer); the epoch with the best
    val_score(predictions on X_va) is kept. Returns (model, info)."""
    set_seed(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    model = EconomicLSTM(X_tr.shape[2], Y_tr.shape[1], lc["hidden_size"], lc["num_layers"], lc["dropout"]).to(device)
    opt = make_optimizer(model, {"optimizer": "adam", "learning_rate": lc["learning_rate"],
                                 "weight_decay": lc["weight_decay"], "momentum": 0.0})
    Xt, Yt, Xv = (torch.as_tensor(a, device=device) for a in (X_tr, Y_tr, X_va))
    g = torch.Generator().manual_seed(seed)
    best, best_epoch, best_state = np.inf, 0, None
    for epoch in range(1, lc["max_epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(Xt), generator=g).split(lc["batch_size"]):
            idx = idx.to(device)
            opt.zero_grad()
            loss = masked_loss(model(Xt[idx]), Yt[idx], "mse")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        score = val_score(_predict(model, Xv))
        if score < best:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= lc["patience"]:
            break
    model.load_state_dict(best_state)
    log(f"    seed {seed}: best epoch {best_epoch} of {epoch}, validation score {best:.4f}")
    return model, {"seed": seed, "best_epoch": best_epoch, "epochs_run": epoch, "val_score": best}


def lstm_forecasts(frame, targets, features: list, cfg: dict, device, log=print) -> tuple[dict, list]:
    """Train one network per seed on the training block, select the epoch on validation (mean RMSE in USD
    over the horizons, the main model's performance index), forecast val and test origins.
    Returns ({split: (seeds, n_origins, n_h) log returns}, run info)."""
    fb, lc = cfg["futures_basis"], cfg["futures_basis"]["lstm"]
    L = lc["lookback"]
    F = frame[features].to_numpy(float)
    train = targets.rows("train")
    mu, sd = np.nanmean(F[train], 0), np.nanstd(F[train], 0) + 1e-12          # training rows only
    Z = np.clip(np.nan_to_num((F - mu) / sd), -fb["clip_sd"], fb["clip_sd"]).astype(np.float32)
    ys = np.nanstd(targets.y[train], 0)                                          # no mean: no drift
    Ys = (targets.y / ys).astype(np.float32)

    def usable(split):
        r = targets.rows(split)
        return r[(r >= L - 1) & ~np.isnan(targets.y[r]).all(1)]

    rows = {s: usable(s) for s in ("train", "val", "test")}
    X = {s: windows(Z, r, L) for s, r in rows.items()}
    val_true = np.where(np.isnan(targets.y[rows["val"]]), np.nan, targets.true_price[rows["val"]])
    val_base = targets.price[rows["val"]]

    def val_rmse(pred_scaled):
        err = val_base[:, None] * np.exp(pred_scaled * ys) - val_true
        return float(np.mean(np.sqrt(np.nanmean(err ** 2, axis=0))))

    out, info = {"val": [], "test": []}, []
    for seed in lc["seeds"]:
        model, run = train_lstm(X["train"], Ys[rows["train"]], X["val"], val_rmse, lc, seed, device, log)
        info.append(run)
        for s in out:
            out[s].append(_predict(model, torch.as_tensor(X[s], device=device)) * ys)
    return {s: np.stack(v) for s, v in out.items()}, info
