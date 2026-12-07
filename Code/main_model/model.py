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

Gamma memory (de Vries & Principe, 1992; GammaMemory below) generalises the TDNN's tapped delays:
tap k is a leaky filter of tap k-1, x_k(t) = (1 - mu) x_k(t-1) + mu x_{k-1}(t-1), with a learnable mu
per input, so the network learns its own memory depth (mean depth of tap k = k / mu days) with very
few weights. mu = 1 gives back the plain tapped delay line x_k(t) = x(t-k). Used in three places:
  model.gamma.enabled: true        an extra branch on the long-memory inputs with its own (longer)
                                   window, model.gamma.lookback (default 1000 days > the TDNN's 250)
  model.long_memory.type: gamma    the long branch itself is a gamma memory (window = long lookback)
  model.feedback.memory: gamma     the prediction-feedback inputs (main_model/feedback.py) go through
                                   their own gamma memory instead of the long branch
Every extra branch is fused next to the others. The feedback columns (FB_*) are the last columns of
x_long; the dataset cuts x_long with the longest window any branch needs (data.long_window) and each
branch takes the last days it needs.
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


class GammaMemory(nn.Module):
    """Gamma memory: `order` leaky taps per input and per memory bank, mu learnable per input and bank.

    The recursion is linear, so tap k's response to an input l days back has the closed form
    g_k(l) = C(l-1, k-1) mu^k (1-mu)^(l-k) for l >= k (a negative-binomial weighting that sums to 1).
    The taps are therefore one weighted sum over the window instead of a loop over days; days before
    the window count as 0 (zero initial state). Output: tap 0 (the origin's value) and the
    order x banks gamma taps of every input, flattened to (batch, n_in * (1 + banks * order)).
    """

    def __init__(self, n_in: int, order: int, lookback: int, mu_init=(0.25, 0.04)):
        super().__init__()
        mu = torch.tensor(list(mu_init), dtype=torch.float32).clamp(1e-3, 0.99)
        self.raw_mu = nn.Parameter(torch.logit(mu)[None, :].repeat(n_in, 1))      # (n_in, banks)
        self.order, self.lookback = order, lookback
        lag = torch.arange(lookback, dtype=torch.float32)[:, None]                 # 0 = the origin
        k = torch.arange(1, order + 1, dtype=torch.float32)[None, :]
        logc = torch.lgamma(lag.clamp(min=1)) - torch.lgamma(k) - torch.lgamma((lag - k + 1).clamp(min=1))
        self.register_buffer("logc", torch.where(lag >= k, logc, torch.full_like(logc, -torch.inf)))
        self.register_buffer("k", k)
        self.register_buffer("excess", (lag - k).clamp(min=0))
        self.n_out = n_in * (1 + len(mu) * order)

    def mu(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_mu).clamp(1e-4, 0.999)

    def depth(self) -> torch.Tensor:
        """Mean memory depth of the last tap, order / mu, in days: (n_in, banks)."""
        return self.order / self.mu()

    def kernels(self, length: int) -> torch.Tensor:
        mu = self.mu()[:, :, None, None]                                           # (n_in, banks, 1, 1)
        logg = self.logc[:length] + self.k * torch.log(mu) + self.excess[:length] * torch.log1p(-mu)
        return torch.exp(logg)                                                     # (n_in, banks, lag, order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, time, n_in), last row = the origin -> (batch, n_out)"""
        x = x[:, -self.lookback:]
        taps = torch.einsum("blf,fmlk->bfmk", x.flip(1), self.kernels(x.shape[1]))
        return torch.cat([x[:, -1], taps.flatten(1)], dim=1)


class GammaEncoder(nn.Module):
    """Gamma memory followed by a two-layer dense network, tanh output like the other branches."""

    def __init__(self, n_in: int, hidden_size: int, order: int, lookback: int, mu_init, dropout: float):
        super().__init__()
        self.memory = GammaMemory(n_in, order, lookback, mu_init)
        self.net = nn.Sequential(nn.Linear(self.memory.n_out, hidden_size), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_size, hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(self.memory(x)))


def set_forget_bias(lstm: nn.LSTM, value: float) -> None:
    """Start every forget gate open (Gers et al., 2000; Goodfellow et al., Deep Learning, 10.10.1).

    PyTorch draws all LSTM biases from U(-1/sqrt(H), 1/sqrt(H)), so a forget gate starts at
    sigmoid(~0) = 0.5 and the cell keeps only 0.5^n of an input n days back: over a 250-day window
    the early days are invisible to the first gradient steps. With bias `value` (1 or more) the
    gate starts near sigmoid(1) = 0.73 or higher and the cell carries information through the window.
    PyTorch has two bias vectors (input and hidden) with gate order i, f, g, o: the forget slice of
    b_ih is set to `value` and that of b_hh to 0, so their sum is `value`. Other weights unchanged.
    """
    H = lstm.hidden_size
    with torch.no_grad():
        for k in range(lstm.num_layers):
            getattr(lstm, f"bias_ih_l{k}")[H:2 * H].fill_(value)
            getattr(lstm, f"bias_hh_l{k}")[H:2 * H].zero_()


GAMMA_DEFAULTS = {"enabled": False, "lookback": 1000, "order": 8, "mu_init": [0.25, 0.04], "hidden_size": 32,
                  "dropout": 0.2, "mu_lr_mult": 1.0}
FEEDBACK_DEFAULTS = {"enabled": False, "kind": "error", "memory": "gamma", "folds": 3, "lookback": 250, "order": 4,
                     "mu_init": [0.5, 0.1], "hidden_size": 16, "dropout": 0.2}


def gamma_cfg(cfg: dict) -> dict:
    return {**GAMMA_DEFAULTS, **(cfg["model"].get("gamma") or {})}


def feedback_cfg(cfg: dict) -> dict:
    return {**FEEDBACK_DEFAULTS, **(cfg["model"].get("feedback") or {})}


class DualMemoryLSTM(nn.Module):
    def __init__(self, n_long: int, n_short: int, chart_shape: tuple[int, int], n_horizons: int, cfg: dict,
                 n_feedback: int = 0):
        super().__init__()
        m = cfg["model"]
        lm, sm, ch, fu = m["long_memory"], m["short_memory"], m["chart"], m["fusion"]
        ga, fb = gamma_cfg(cfg), feedback_cfg(cfg)
        self.long_type = lm.get("type", "lstm")
        self.long_lookback = lm["lookback"]
        # feedback columns are the last n_feedback columns of x_long
        self.n_exo = n_long - n_feedback                    # long-memory inputs without the feedback
        self.fb_gamma = n_feedback > 0 and fb["memory"] == "gamma"
        if n_feedback and fb["memory"] not in ("long", "gamma"):
            raise ValueError(f"model.feedback.memory must be long or gamma, not {fb['memory']!r}")
        n_long = self.n_exo if self.fb_gamma else n_long     # inputs of the long branch
        if self.long_type == "gamma":
            self.long = GammaEncoder(n_long, lm["hidden_size"], ga["order"], lm["lookback"], ga["mu_init"],
                                     lm["dropout"])
        elif self.long_type == "tdnn":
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
        self.gamma = GammaEncoder(self.n_exo, ga["hidden_size"], ga["order"], ga["lookback"], ga["mu_init"],
                                  ga["dropout"]) if ga["enabled"] else None
        if self.gamma is not None:
            n_fused += ga["hidden_size"]
        self.feedback = GammaEncoder(n_feedback, fb["hidden_size"], fb["order"], fb["lookback"], fb["mu_init"],
                                     fb["dropout"]) if self.fb_gamma else None
        if self.feedback is not None:
            n_fused += fb["hidden_size"]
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
        fb_bias = m.get("lstm_forget_bias")
        if fb_bias is not None:
            for mod in self.modules():
                if isinstance(mod, nn.LSTM):
                    set_forget_bias(mod, fb_bias)

    def forward(self, x_long, x_short, chart):
        xl = (x_long[..., :self.n_exo] if self.fb_gamma else x_long)[:, -self.long_lookback:]
        if self.long_type in ("tdnn", "gamma"):
            e_long = self.long(xl)
        else:
            _, (h_long, _) = self.long(xl)                # last hidden state of the top layer
            e_long = h_long[-1]
        _, (h_short, _) = self.short(x_short)
        parts = [e_long, h_short[-1]]
        if self.interaction == "product":
            parts.append(torch.tanh(self.inter(e_long)) * h_short[-1])
        if self.use_chart:
            parts.append(self.chart(chart))
        if self.gamma is not None:
            parts.append(self.gamma(x_long[..., :self.n_exo]))
        if self.feedback is not None:
            parts.append(self.feedback(x_long[..., self.n_exo:]))
        return self.head(torch.cat(parts, dim=1))


def build_model(data, cfg: dict) -> DualMemoryLSTM:
    n_fb = sum(c.startswith("FB_") for c in data.long_cols)
    if feedback_cfg(cfg)["enabled"] and not n_fb:
        raise SystemExit("model.feedback.enabled but the data has no FB_ columns: add them with "
                         "main_model.feedback.add_feedback (two-stage training)")
    return DualMemoryLSTM(len(data.long_cols), len(data.short_cols), data.images.shape[1:],
                          len(data.horizons), cfg, n_feedback=n_fb)


def gamma_depths(model: nn.Module) -> dict:
    """Learned mean memory depth (order / mu, days) of every gamma memory: mean per bank over inputs."""
    return {name: [round(float(v), 1) for v in m.depth().detach().mean(dim=0)]
            for name, m in model.named_modules() if isinstance(m, GammaMemory)}


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> np.ndarray:
    model.eval()
    out = [model(xl.to(device), xs.to(device), im.to(device)).cpu() for xl, xs, im, _ in loader]
    return torch.cat(out).numpy()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
