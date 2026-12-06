"""
Evaluate the trained main model on the test year (2026).

Loads Code/results/main_model.pt, rebuilds the inputs with the SAME configuration and
scaling statistics used in training, and scores the forecasts in USD per barrel.

Outputs (Code/results/)
  test_metrics.csv / .md     RMSE, MAE, MAPE and directional accuracy per horizon
  test_predictions_h<h>.csv  origin date, target date, price at origin, true and forecast price
  test_forecast.png          true vs forecast WTI per horizon

Usage (from Code/):
    python -m main_model.test
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from main_model.data import WindowDataset, prepare, price_metrics
from main_model.model import build_model, get_device, predict
from project import load_config, path


def main():
    ckpt_file = path(load_config(), "results_dir", "main_model.pt")
    if not ckpt_file.exists():
        raise SystemExit(f"{ckpt_file} not found - run main_model.train first")
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    cfg, device = ckpt["config"], get_device()

    data = prepare(cfg, stats=ckpt["stats"])
    model = build_model(data, cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    ix = data.splits["test"]
    print(f"test {len(ix)} origins {data.dates[ix[0]].date()} .. {data.dates[ix[-1]].date()} "
          f"(model from epoch {ckpt['epoch']})")

    pred = predict(model, DataLoader(WindowDataset(data, "test", cfg), batch_size=256), device)
    metrics = price_metrics(data, "test", pred)
    metrics.to_csv(path(cfg, "results_dir", "test_metrics.csv"), index=False)
    metrics.round(4).to_markdown(path(cfg, "results_dir", "test_metrics.md"), index=False)
    print(metrics.round(4).to_string(index=False))

    pred_price = data.to_price(ix, pred)                     # growth -> level from the last observed price
    fig, axes = plt.subplots(len(data.horizons), 1, figsize=(10, 2.8 * len(data.horizons)), sharex=True)
    for j, (h, ax) in enumerate(zip(data.horizons, np.atleast_1d(axes))):
        ok = ~np.isnan(data.y[ix, j])
        df = pd.DataFrame({"origin_date": data.dates[ix][ok], "target_date": data.target_dates[ix, j][ok],
                           "base_price": data.price[ix][ok], "true_price": data.true_price[ix, j][ok],
                           "pred_price": pred_price[ok, j]})
        df.to_csv(path(cfg, "results_dir", f"test_predictions_h{h}.csv"), index=False)
        ax.plot(df.target_date, df.true_price, lw=1, label="WTI")
        ax.plot(df.target_date, df.pred_price, lw=1, label=f"forecast {h} day(s) ahead")
        r = metrics.set_index("horizon").loc[h]
        ax.set_title(f"h = {h}: RMSE {r.rmse_usd:.2f} USD, direction {100 * r.dir_acc:.1f}%", fontsize=9)
        ax.set_ylabel("USD/bbl")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path(cfg, "results_dir", "test_forecast.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
