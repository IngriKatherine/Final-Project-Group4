"""Recurrent forecasters in PyTorch.

Both models read a window x of shape (batch, lookback, n_features) and output
one number per sample: the (scaled) h-step-ahead target.

    h_t = RNN(x_1 .. x_T)            # LSTM or GRU, num_layers stacked
    y_hat = W * dropout(h_T) + b     # linear head on the last hidden state

TODO (modeling owner):
  * try an attention / mean-pool head instead of the last hidden state
  * try predicting all horizons at once (multi-output head) vs. one model per horizon
"""
from __future__ import annotations

import torch
from torch import nn


class RNNForecaster(nn.Module):
    def __init__(self, n_features: int, cell: str = "lstm", hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2, bidirectional: bool = False):
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell.lower()]
        self.rnn = rnn_cls(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)            # (batch, T, hidden)
        return self.head(out[:, -1, :]).squeeze(-1)


class RegimeSwitchingRNN(RNNForecaster):
    """LSTM/GRU with one output head per volatility regime (a neural Markov-switching model).

        h_T        = RNN(x_1 .. x_T)                    shared recurrent encoder
        p_T        = P(S_T = stressed | r_1..r_T)       Hamilton filter, 10_regimes.py
        y_hat      = (1 - p_T) * head_calm(h_T) + p_T * head_stress(h_T)

    As in a Markov-switching regression, the forecast is a probability-weighted blend of
    regime-specific forecasts; here each regime's forecast is a learned function of the
    window. p_T is the last input column (P_STRESS) at the last time step, un-scaled with
    the training-set scaler statistics stored as buffers, so the gate is the probability
    itself and is known at the forecast origin.
    """

    def __init__(self, n_features: int, gate_mean: float, gate_scale: float, **kw):
        super().__init__(n_features, **kw)
        out_dim = self.head[1].in_features
        self.head_stress = nn.Sequential(nn.Dropout(self.head[0].p), nn.Linear(out_dim, 1))
        self.register_buffer("gate_mean", torch.tensor(float(gate_mean)))
        self.register_buffer("gate_scale", torch.tensor(float(gate_scale)))

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        return (x[:, -1, -1] * self.gate_scale + self.gate_mean).clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        h = out[:, -1, :]
        p = self.gate(x)
        return (1 - p) * self.head(h).squeeze(-1) + p * self.head_stress(h).squeeze(-1)


REGIME_SWITCHING = {"rslstm": "lstm", "rsgru": "gru"}   # model type -> recurrent cell


def build_model(cfg: dict, n_features: int, gate: tuple[float, float] | None = None) -> RNNForecaster:
    """`gate` = (mean, scale) of the P_STRESS column in the training scaler; needed for
    the regime-switching types rslstm / rsgru."""
    m = cfg["model"]
    if m["type"] in REGIME_SWITCHING:
        if gate is None:
            raise ValueError(f"{m['type']} needs the P_STRESS scaler stats (use a *_regime feature set)")
        return RegimeSwitchingRNN(
            n_features, gate_mean=gate[0], gate_scale=gate[1],
            cell=REGIME_SWITCHING[m["type"]], hidden_size=m["hidden_size"], num_layers=m["num_layers"],
            dropout=m["dropout"], bidirectional=m.get("bidirectional", False),
        )
    return RNNForecaster(
        n_features=n_features,
        cell=m["type"],
        hidden_size=m["hidden_size"],
        num_layers=m["num_layers"],
        dropout=m["dropout"],
        bidirectional=m.get("bidirectional", False),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
