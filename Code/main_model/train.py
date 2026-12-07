"""
Train the main model (dual-memory LSTM + chart embedding).

Each epoch: forward pass on mini-batches of the training years, masked loss on the
standardised log returns, backpropagation, gradient clipping and a gradient-descent step
(Adam or SGD with momentum). After each epoch the performance index chosen in config.yaml
(training.performance_index) is computed on the validation year in USD per barrel; the epoch
with the best value is kept, and training stops after `patience` epochs without improvement.

Outputs (Code/results/)
  main_model.pt          weights + config + scaling statistics (everything test.py needs)
  training_history.csv   loss and performance index per epoch
  training_curves.png

Usage (from Code/):
    python -m main_model.train
"""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from main_model.data import WindowDataset, prepare, price_metrics
from main_model.model import build_model, gamma_cfg, get_device, predict
from project import load_config, path, set_seed

HIGHER_IS_BETTER = {"dir_acc"}


def masked_loss(pred: torch.Tensor, y: torch.Tensor, kind: str) -> torch.Tensor:
    """Loss over the targets that exist (a masked target is NaN)."""
    mask = ~torch.isnan(y)
    if kind == "huber":
        per = torch.nn.functional.huber_loss(pred, torch.nan_to_num(y), reduction="none")
    else:
        per = (pred - torch.nan_to_num(y)) ** 2
    return (per * mask).sum() / mask.sum().clamp(min=1)


def param_groups(model, t: dict, mu_lr_mult: float = 1.0) -> list[dict]:
    """The gamma-memory mu parameters (raw_mu) get their own group: learning rate x mu_lr_mult and no
    weight decay (decay would pull every mu towards 0.5, i.e. a fixed memory depth). Training stops
    after a few epochs, so at the common learning rate mu hardly leaves its initial value."""
    mu = [p for n, p in model.named_parameters() if n.endswith("raw_mu")]
    rest = [p for n, p in model.named_parameters() if not n.endswith("raw_mu")]
    groups = [{"params": rest}]
    if mu:
        groups.append({"params": mu, "lr": t["learning_rate"] * mu_lr_mult, "weight_decay": 0.0})
    return groups


def make_optimizer(model, t: dict, mu_lr_mult: float = 1.0):
    """adam: L2 penalty added to the gradient, so Adam's adaptive step sizes rescale (weaken) it;
    adamw: decoupled weight decay (Loshchilov & Hutter), every weight shrinks by lr * weight_decay per step."""
    groups = param_groups(model, t, mu_lr_mult)
    if t["optimizer"] == "sgd":
        return torch.optim.SGD(groups, lr=t["learning_rate"], momentum=t["momentum"],
                               weight_decay=t["weight_decay"])
    if t["optimizer"] == "adamw":
        return torch.optim.AdamW(groups, lr=t["learning_rate"], weight_decay=t["weight_decay"])
    if t["optimizer"] != "adam":
        raise ValueError(f"training.optimizer must be adam, adamw or sgd, not {t['optimizer']!r}")
    return torch.optim.Adam(groups, lr=t["learning_rate"], weight_decay=t["weight_decay"])


def main():
    cfg = load_config()
    t = cfg["training"]
    set_seed(cfg["seed"])
    device = get_device()

    if (cfg["model"].get("feedback") or {}).get("enabled"):
        raise SystemExit("model.feedback needs two-stage training: use main_model.rolling_select (final year 2026)")
    data = prepare(cfg)
    for s in ("train", "val"):
        ix = data.splits[s]
        print(f"{s:<5} {len(ix):>5} origins  {data.dates[ix[0]].date()} .. {data.dates[ix[-1]].date()}")
    train_dl = DataLoader(WindowDataset(data, "train", cfg), batch_size=t["batch_size"], shuffle=True,
                          num_workers=t["num_workers"])
    val_dl = DataLoader(WindowDataset(data, "val", cfg), batch_size=256, shuffle=False)

    model = build_model(data, cfg).to(device)
    opt = make_optimizer(model, t, gamma_cfg(cfg)["mu_lr_mult"])
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}")

    index = t["performance_index"]
    sign = -1 if index in HIGHER_IS_BETTER else 1             # minimise sign * index
    best, best_epoch, history = np.inf, 0, []
    ckpt = path(cfg, "results_dir", "main_model.pt")

    for epoch in range(1, t["max_epochs"] + 1):
        t0 = time.time()
        model.train()
        losses = []
        for xl, xs, im, y in train_dl:
            xl, xs, im, y = xl.to(device), xs.to(device), im.to(device), y.to(device)
            opt.zero_grad()
            loss = masked_loss(model(xl, xs, im), y, t["loss"])     # forward
            loss.backward()                                         # backpropagation
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()                                              # gradient-descent step
            losses.append(loss.item())

        val_pred = predict(model, val_dl, device)
        val_loss = masked_loss(torch.from_numpy(val_pred), torch.from_numpy(data.y[data.splits["val"]]),
                               t["loss"]).item()
        m = price_metrics(data, "val", val_pred)
        score = float(m[index].mean())                              # averaged over the horizons
        history.append({"epoch": epoch, "train_loss": np.mean(losses), "val_loss": val_loss,
                        f"val_{index}": score, **{f"val_{index}_h{h}": v for h, v in zip(m.horizon, m[index])}})
        improved = sign * score < best
        if improved:
            best, best_epoch = sign * score, epoch
            torch.save({"state_dict": model.state_dict(), "config": cfg, "stats": data.stats,
                        "long_cols": data.long_cols, "short_cols": data.short_cols,
                        "epoch": epoch, "val_metrics": m.to_dict("records")}, ckpt)
        print(f"epoch {epoch:>3}  train {np.mean(losses):.4f}  val {val_loss:.4f}  "
              f"val {index} {score:.4f}{'  *' if improved else ''}  ({time.time() - t0:.0f}s)")
        if epoch - best_epoch >= t["patience"]:
            print(f"early stop: no better {index} for {t['patience']} epochs")
            break

    hist = pd.DataFrame(history)
    hist.to_csv(path(cfg, "results_dir", "training_history.csv"), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(hist.epoch, hist.train_loss, label="train")
    ax[0].plot(hist.epoch, hist.val_loss, label="validation")
    ax[0].set(title=f"{t['loss']} loss (standardised returns)", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(hist.epoch, hist[f"val_{index}"])
    ax[1].axvline(best_epoch, color="grey", ls="--", lw=0.8)
    ax[1].set(title=f"validation {index} (best epoch {best_epoch})", xlabel="epoch")
    fig.tight_layout()
    fig.savefig(path(cfg, "results_dir", "training_curves.png"), dpi=150)
    plt.close(fig)
    print(f"best epoch {best_epoch}: validation {index} = {sign * best:.4f} -> {ckpt}")


if __name__ == "__main__":
    main()
