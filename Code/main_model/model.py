"""
The main model: a dual-memory LSTM with a chart-image embedding.

                 x_long  (250 days: WTI + FRED/Yahoo drivers) --> LSTM (2 layers) --> h_long  -+
                 x_short (20 days: WTI + Hormuz satellite supply) --> LSTM ---------> h_short -+--> MLP --> one log-return
                 chart   (latest 20-day WTI chart image)      --> CNN encoder ----> e_chart  -+          forecast per horizon

The long branch carries the slow macro-financial relationships (the ARIMAX-type drivers), the
short branch the recent price path and the physical supply seen from space, and the chart
embedding adds the visual price pattern as extra neurons in the fusion layer. Everything is
trained together, end to end, by backpropagation.

`model.chart.enabled: false` drops the chart branch (no encoder, no embedding neurons), so
main_model/chart_ablation.py can test whether the chart adds anything. Default: enabled.
`model.long_memory.type: tdnn` replaces the long-memory LSTM by a time-delay neural network
(TDNNEncoder below) with the same output size, so the rest of the model is unchanged. Default: lstm.
`model.fusion.interaction: product` adds an interaction layer: the long (macro / exogenous) branch
output is projected to the short-branch size and multiplied element-wise with the short (WTI +
satellite supply) branch output; the product is fused next to the two outputs. Default: concat.
`model.fusion.num_layers` sets the hidden layers of the fusion MLP (default 1);
`model.short_memory.dropout` the dropout between stacked short-memory LSTM layers (default 0).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from input_models.charts.chart_cnn import ChartEncoder


class TDNNEncoder(nn.Module):
    """Time-delay neural network (Waibel et al., 1989): 1-D convolutions along the time axis.

    Each layer combines every input with its values `dilation` days earlier and later in a fixed
    pattern (the time delays). Dilations 1, 2, 4, ... double the reach per layer, so with kernel 3
    and dilations up to 64 the last output sees 255 days: the whole 250-day window. Left padding
    keeps it causal; the output at the last day goes through a dense layer to `hidden_size`
    numbers, the same size as the LSTM's last hidden state it replaces.
    """

    def __init__(self, n_in: int, hidden_size: int, channels: int = 32, kernel_size: int = 3,
                 dilations=(1, 2, 4, 8, 16, 32, 64), dropout: float = 0.2):
        super().__init__()
        layers, c = [], n_in
        for d in dilations:
            layers += [nn.ConstantPad1d(((kernel_size - 1) * d, 0), 0.0),
                       nn.Conv1d(c, channels, kernel_size, dilation=d), nn.ReLU(), nn.Dropout(dropout)]
            c = channels
        self.net = nn.Sequential(*layers)
        self.out = nn.Linear(channels, hidden_size)
        self.receptive_field = 1 + (kernel_size - 1) * sum(dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, time, features) -> (batch, hidden_size)"""
        z = self.net(x.transpose(1, 2))                   # (batch, channels, time)
        return torch.tanh(self.out(z[:, :, -1]))           # tanh: same range as an LSTM state


class DualMemoryLSTM(nn.Module):
    def __init__(self, n_long: int, n_short: int, chart_shape: tuple[int, int], n_horizons: int, cfg: dict):
        super().__init__()
        m = cfg["model"]
        lm, sm, ch, fu = m["long_memory"], m["short_memory"], m["chart"], m["fusion"]
        self.long_type = lm.get("type", "lstm")
        if self.long_type == "tdnn":
            td = lm.get("tdnn", {})
            self.long = TDNNEncoder(n_long, lm["hidden_size"], td.get("channels", 32), td.get("kernel_size", 3),
                                    td.get("dilations", (1, 2, 4, 8, 16, 32, 64)), td.get("dropout", lm["dropout"]))
        else:
            self.long = nn.LSTM(n_long, lm["hidden_size"], lm["num_layers"], batch_first=True,
                                dropout=lm["dropout"] if lm["num_layers"] > 1 else 0.0)
        self.short = nn.LSTM(n_short, sm["hidden_size"], sm["num_layers"], batch_first=True,
                             dropout=sm.get("dropout", 0.0) if sm["num_layers"] > 1 else 0.0)
        self.use_chart = ch.get("enabled", True)
        self.chart = ChartEncoder(*chart_shape, channels=ch["channels"], embedding_dim=ch["embedding_dim"],
                                  dropout=ch["dropout"]) if self.use_chart else None
        n_fused = lm["hidden_size"] + sm["hidden_size"] + (ch["embedding_dim"] if self.use_chart else 0)
        self.interaction = fu.get("interaction", "concat")
        if self.interaction == "product":            # exogenous (long) branch x WTI / supply (short) branch
            self.inter = nn.Linear(lm["hidden_size"], sm["hidden_size"])
            n_fused += sm["hidden_size"]
        elif self.interaction != "concat":
            raise ValueError(f"model.fusion.interaction must be concat or product, not {self.interaction!r}")
        layers, n = [], n_fused
        for _ in range(fu.get("num_layers", 1)):     # hidden layers of the fusion MLP
            layers += [nn.Linear(n, fu["hidden_size"]), nn.ReLU(), nn.Dropout(fu["dropout"])]
            n = fu["hidden_size"]
        self.head = nn.Sequential(*layers, nn.Linear(n, n_horizons))

    def forward(self, x_long, x_short, chart):
        if self.long_type == "tdnn":
            e_long = self.long(x_long)
        else:
            _, (h_long, _) = self.long(x_long)            # last hidden state of the top layer
            e_long = h_long[-1]
        _, (h_short, _) = self.short(x_short)
        parts = [e_long, h_short[-1]]
        if self.interaction == "product":
            parts.append(torch.tanh(self.inter(e_long)) * h_short[-1])
        if self.use_chart:
            parts.append(self.chart(chart))
        return self.head(torch.cat(parts, dim=1))


def build_model(data, cfg: dict) -> DualMemoryLSTM:
    return DualMemoryLSTM(len(data.long_cols), len(data.short_cols), data.images.shape[1:],
                          len(data.horizons), cfg)


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> np.ndarray:
    model.eval()
    out = [model(xl.to(device), xs.to(device), im.to(device)).cpu() for xl, xs, im, _ in loader]
    return torch.cat(out).numpy()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
