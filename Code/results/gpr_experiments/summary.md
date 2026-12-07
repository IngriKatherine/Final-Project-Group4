# GPR as growth: price RMSE (USD/bbl)

Seeds [0, 1, 2]; forecasts averaged over seeds. Base setup: config.yaml with the GPR switched as listed. Choose on validation (2025); test (2026) reported alongside. Lower is better.

Best on validation (mean over horizons): **GPR growth raw, delay 3d**.

## Validation 2025

| model                      |   h=1 |   h=5 |   h=20 |   mean | mean vs no GPR   |
|:---------------------------|------:|------:|-------:|-------:|:-----------------|
| GPR growth raw, delay 3d   | 1.309 | 2.916 |  3.488 |  2.571 | -5.1%            |
| GPR growth mean, delay 9d  | 1.301 | 3.024 |  3.568 |  2.631 | -2.9%            |
| GPR growth raw, delay 1d   | 1.301 | 2.963 |  3.646 |  2.637 | -2.6%            |
| GPR growth mean, delay 6d  | 1.303 | 3.013 |  3.613 |  2.643 | -2.4%            |
| GPR growth mean, delay 8d  | 1.292 | 2.98  |  3.713 |  2.662 | -1.7%            |
| GPR growth mean, delay 7d  | 1.302 | 2.989 |  3.715 |  2.668 | -1.5%            |
| GPR growth raw, delay 2d   | 1.295 | 2.994 |  3.726 |  2.672 | -1.4%            |
| GPR growth raw, delay 9d   | 1.303 | 3.033 |  3.713 |  2.683 | -0.9%            |
| GPR growth raw, delay 10d  | 1.31  | 3.05  |  3.702 |  2.687 | -0.8%            |
| GPR growth raw, delay 7d   | 1.313 | 3.033 |  3.728 |  2.691 | -0.6%            |
| GPR growth mean, delay 4d  | 1.296 | 3.011 |  3.783 |  2.697 | -0.4%            |
| GPR growth mean, delay 3d  | 1.296 | 3.018 |  3.779 |  2.698 | -0.4%            |
| GPR growth mean, delay 5d  | 1.299 | 3.014 |  3.785 |  2.699 | -0.3%            |
| GPR growth raw, delay 4d   | 1.294 | 2.989 |  3.827 |  2.703 | -0.2%            |
| No GPR                     | 1.294 | 3.023 |  3.809 |  2.708 | +0.0%            |
| GPR growth mean, delay 2d  | 1.296 | 3.004 |  3.84  |  2.713 | +0.2%            |
| GPR growth mean, delay 10d | 1.299 | 3.051 |  3.792 |  2.714 | +0.2%            |
| GPR growth raw, delay 6d   | 1.299 | 3.021 |  3.83  |  2.717 | +0.3%            |
| GPR growth raw, delay 5d   | 1.293 | 3.014 |  3.853 |  2.72  | +0.4%            |
| GPR growth raw, delay 8d   | 1.293 | 3.02  |  3.933 |  2.749 | +1.5%            |
| GPR growth mean, delay 1d  | 1.3   | 3.047 |  3.912 |  2.753 | +1.6%            |
| Random walk                | 1.286 | 3.033 |  4.16  |  2.826 | +4.3%            |

## Test 2026

| model                      |   h=1 |   h=5 |   h=20 |   mean | mean vs no GPR   |
|:---------------------------|------:|------:|-------:|-------:|:-----------------|
| Random walk                | 3.624 | 7.474 | 15.129 |  8.742 | -0.6%            |
| No GPR                     | 3.595 | 7.449 | 15.336 |  8.794 | +0.0%            |
| GPR growth mean, delay 1d  | 3.585 | 7.371 | 15.311 |  8.755 | -0.4%            |
| GPR growth mean, delay 2d  | 3.61  | 7.563 | 15.428 |  8.867 | +0.8%            |
| GPR growth mean, delay 3d  | 3.593 | 7.42  | 15.307 |  8.773 | -0.2%            |
| GPR growth mean, delay 4d  | 3.582 | 7.402 | 15.285 |  8.756 | -0.4%            |
| GPR growth mean, delay 5d  | 3.583 | 7.524 | 15.364 |  8.824 | +0.3%            |
| GPR growth mean, delay 6d  | 3.575 | 7.412 | 15.367 |  8.785 | -0.1%            |
| GPR growth mean, delay 7d  | 3.585 | 7.463 | 15.375 |  8.808 | +0.2%            |
| GPR growth mean, delay 8d  | 3.593 | 7.444 | 15.251 |  8.762 | -0.4%            |
| GPR growth mean, delay 9d  | 3.589 | 7.398 | 15.262 |  8.75  | -0.5%            |
| GPR growth mean, delay 10d | 3.591 | 7.566 | 15.387 |  8.848 | +0.6%            |
| GPR growth raw, delay 1d   | 3.614 | 7.828 | 16.391 |  9.278 | +5.5%            |
| GPR growth raw, delay 2d   | 3.599 | 7.48  | 15.438 |  8.839 | +0.5%            |
| GPR growth raw, delay 3d   | 3.569 | 7.457 | 15.438 |  8.821 | +0.3%            |
| GPR growth raw, delay 4d   | 3.585 | 7.421 | 15.281 |  8.762 | -0.4%            |
| GPR growth raw, delay 5d   | 3.585 | 7.414 | 15.029 |  8.676 | -1.3%            |
| GPR growth raw, delay 6d   | 3.585 | 7.424 | 15.257 |  8.755 | -0.4%            |
| GPR growth raw, delay 7d   | 3.582 | 7.509 | 15.344 |  8.812 | +0.2%            |
| GPR growth raw, delay 8d   | 3.594 | 7.426 | 15.162 |  8.727 | -0.8%            |
| GPR growth raw, delay 9d   | 3.598 | 7.496 | 15.425 |  8.84  | +0.5%            |
| GPR growth raw, delay 10d  | 3.574 | 7.411 | 15.136 |  8.707 | -1.0%            |
