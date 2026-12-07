# GPR as level: price RMSE (USD/bbl)

Seeds [0, 1, 2]; forecasts averaged over seeds. Base setup: config.yaml with the GPR switched as listed. Choose on validation (2025); test (2026) reported alongside. Lower is better.

Best on validation (mean over horizons): **GPR level raw, delay 4d**.

## Validation 2025

| model                     |   h=1 |   h=5 |   h=20 |   mean | mean vs no GPR   |
|:--------------------------|------:|------:|-------:|-------:|:-----------------|
| GPR level raw, delay 4d   | 1.275 | 2.708 |  3.475 |  2.486 | -9.6%            |
| GPR level mean, delay 4d  | 1.272 | 2.703 |  3.504 |  2.493 | -9.3%            |
| GPR level raw, delay 2d   | 1.284 | 2.842 |  3.533 |  2.553 | -7.2%            |
| GPR level raw, delay 8d   | 1.271 | 2.804 |  3.613 |  2.563 | -6.8%            |
| GPR level mean, delay 2d  | 1.29  | 2.811 |  3.608 |  2.57  | -6.5%            |
| GPR level raw, delay 10d  | 1.307 | 2.994 |  3.488 |  2.596 | -5.6%            |
| GPR level mean, delay 5d  | 1.283 | 2.899 |  3.616 |  2.599 | -5.5%            |
| GPR level mean, delay 1d  | 1.286 | 2.916 |  3.609 |  2.603 | -5.3%            |
| GPR level raw, delay 3d   | 1.288 | 2.859 |  3.667 |  2.605 | -5.3%            |
| GPR level mean, delay 10d | 1.302 | 2.92  |  3.594 |  2.605 | -5.2%            |
| GPR level mean, delay 7d  | 1.293 | 2.924 |  3.615 |  2.611 | -5.0%            |
| GPR level raw, delay 7d   | 1.288 | 2.963 |  3.613 |  2.621 | -4.7%            |
| GPR level mean, delay 9d  | 1.294 | 2.956 |  3.652 |  2.634 | -4.2%            |
| GPR level mean, delay 3d  | 1.288 | 2.991 |  3.711 |  2.663 | -3.1%            |
| GPR level raw, delay 5d   | 1.286 | 2.932 |  3.793 |  2.67  | -2.9%            |
| GPR level raw, delay 1d   | 1.289 | 2.973 |  3.787 |  2.683 | -2.4%            |
| GPR level raw, delay 6d   | 1.287 | 2.967 |  3.816 |  2.69  | -2.2%            |
| GPR level mean, delay 8d  | 1.293 | 2.962 |  3.868 |  2.708 | -1.5%            |
| GPR level raw, delay 9d   | 1.294 | 3.025 |  3.877 |  2.732 | -0.6%            |
| GPR level mean, delay 6d  | 1.289 | 3.017 |  3.905 |  2.737 | -0.5%            |
| No GPR                    | 1.292 | 3.026 |  3.93  |  2.749 | +0.0%            |
| Random walk               | 1.286 | 3.033 |  4.16  |  2.826 | +2.8%            |

## Test 2026

| model                     |   h=1 |   h=5 |   h=20 |   mean | mean vs no GPR   |
|:--------------------------|------:|------:|-------:|-------:|:-----------------|
| Random walk               | 3.624 | 7.474 | 15.129 |  8.742 | -0.2%            |
| No GPR                    | 3.599 | 7.445 | 15.224 |  8.756 | +0.0%            |
| GPR level mean, delay 1d  | 3.62  | 7.582 | 15.744 |  8.982 | +2.6%            |
| GPR level mean, delay 2d  | 3.6   | 7.708 | 15.552 |  8.954 | +2.3%            |
| GPR level mean, delay 3d  | 3.608 | 7.466 | 15.148 |  8.741 | -0.2%            |
| GPR level mean, delay 4d  | 3.64  | 8.049 | 15.662 |  9.117 | +4.1%            |
| GPR level mean, delay 5d  | 3.629 | 7.953 | 16.137 |  9.24  | +5.5%            |
| GPR level mean, delay 6d  | 3.607 | 7.476 | 15.209 |  8.764 | +0.1%            |
| GPR level mean, delay 7d  | 3.598 | 7.471 | 15.209 |  8.759 | +0.0%            |
| GPR level mean, delay 8d  | 3.603 | 7.413 | 15.045 |  8.687 | -0.8%            |
| GPR level mean, delay 9d  | 3.597 | 7.444 | 15.082 |  8.708 | -0.5%            |
| GPR level mean, delay 10d | 3.592 | 7.5   | 15.31  |  8.801 | +0.5%            |
| GPR level raw, delay 1d   | 3.604 | 7.569 | 15.812 |  8.995 | +2.7%            |
| GPR level raw, delay 2d   | 3.603 | 7.548 | 15.448 |  8.866 | +1.3%            |
| GPR level raw, delay 3d   | 3.589 | 7.398 | 15.223 |  8.737 | -0.2%            |
| GPR level raw, delay 4d   | 3.655 | 8.135 | 15.469 |  9.086 | +3.8%            |
| GPR level raw, delay 5d   | 3.624 | 7.81  | 15.974 |  9.136 | +4.3%            |
| GPR level raw, delay 6d   | 3.626 | 7.687 | 15.65  |  8.988 | +2.6%            |
| GPR level raw, delay 7d   | 3.594 | 7.43  | 15.012 |  8.678 | -0.9%            |
| GPR level raw, delay 8d   | 3.619 | 7.781 | 15.225 |  8.875 | +1.4%            |
| GPR level raw, delay 9d   | 3.61  | 7.456 | 15.09  |  8.719 | -0.4%            |
| GPR level raw, delay 10d  | 3.595 | 7.438 | 15.031 |  8.688 | -0.8%            |
