"""
The main model: a dual-memory LSTM with a chart-image embedding.

                 x_long  (250 days: WTI + FRED/Yahoo drivers) --> LSTM (2 layers) --> h_long  -+
                 x_short (20 days: WTI + Hormuz satellite supply) --> LSTM ---------> h_short -+--> MLP --> one log-return
                 chart   (latest 20-day WTI chart image)      --> CNN encoder ----> e_chart  -+          forecast per horizon

The long branch carries the slow macro-financial relationships (the ARIMAX-type drivers), the
short branch the recent price path and the physical supply seen from space, and the chart
embedding adds the visual price pattern as extra neurons in the fusion layer. Everything is
trained together, end to end, by backpropagation.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from input_models.charts.chart_cnn import ChartEncoder


class DualMemoryLSTM(nn.Module):
    def __init__(self, n_long: int, n_short: int, chart_shape: tuple[int, int], n_horizons: int, cfg: dict):
        super().__init__()
        m = cfg["model"]
        lm, sm, ch, fu = m["long_memory"], m["short_memory"], m["chart"], m["fusion"]
        self.long = nn.LSTM(n_long, lm["hidden_size"], lm["num_layers"], batch_first=True,
                            dropout=lm["dropout"] if lm["num_layers"] > 1 else 0.0)
        self.short = nn.LSTM(n_short, sm["hidden_size"], sm["num_layers"], batch_first=True)
        self.chart = ChartEncoder(*chart_shape, channels=ch["channels"],
                                  embedding_dim=ch["embedding_dim"], dropout=ch["dropout"])
        n_fused = lm["hidden_size"] + sm["hidden_size"] + ch["embedding_dim"]
        self.head = nn.Sequential(nn.Linear(n_fused, fu["hidden_size"]), nn.ReLU(),
                                  nn.Dropout(fu["dropout"]), nn.Linear(fu["hidden_size"], n_horizons))

    def forward(self, x_long, x_short, chart):
        _, (h_long, _) = self.long(x_long)                # last hidden state of the top layer
        _, (h_short, _) = self.short(x_short)
        fused = torch.cat([h_long[-1], h_short[-1], self.chart(chart)], dim=1)
        return self.head(fused)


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
