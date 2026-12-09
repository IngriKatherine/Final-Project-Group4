"""
Draw the WTI chart images once and save them for the main model.

Every `charts.window` trading days of WTI futures OHLCV become one black-and-white chart
(Ren et al., 2024): 3 pixel columns per day, volume = brightness. The chart's date is the
LAST day in its window, so it only uses information known at that close.

  Data/YAHOO/ohlcv_WTI.csv -> Data/charts/wti_charts.npz   (images uint8 [N, H, 3*window], dates)
                            -> Data/charts/examples.png     (8 charts, for a visual check)

Usage (from Code/):
    python -m data_collection.build_charts
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from input_models.charts.imaging import clean_ohlcv, make_images
from project import load_config, path


def main():
    cfg = load_config()
    c = cfg["charts"]
    ohlcv = clean_ohlcv(pd.read_csv(path(cfg, "yahoo_dir", "ohlcv_WTI.csv"), index_col=0, parse_dates=True))
    imgs, dates = make_images(ohlcv, c["window"], c["height"], c["style"], c["min_intensity"])

    out = path(cfg, "charts_dir", "wti_charts.npz")
    np.savez_compressed(out, images=imgs, dates=dates.to_numpy().astype("datetime64[D]"))
    print(f"{len(imgs)} charts {imgs.shape[1:]} from {dates[0].date()} to {dates[-1].date()} -> {out}")

    pick = np.linspace(0, len(imgs) - 1, 8).astype(int)
    fig, axes = plt.subplots(2, 4, figsize=(10, 3.2))
    for ax, k in zip(axes.ravel(), pick):
        ax.imshow(imgs[k], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(str(dates[k].date()), fontsize=8)
        ax.axis("off")
    fig.suptitle(f"WTI {c['window']}-day charts ({c['style']})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path(cfg, "charts_dir", "examples.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
