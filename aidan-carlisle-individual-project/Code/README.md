# Aidan Carlisle: code for my part of the Group 4 project

My part: a state-space model of the WTI futures curve (Kalman and Kim filters), tested as extra inputs to
the group's main network (price) and as a volatility forecaster, and a Heston output layer that turns the
main network into a volatility forecaster. The report is in
`../Individual-Final-Project-Report/aidan-carlisle-final-project.pdf`.

## How to run

The scripts import the group's shared modules (`project`, `main_model`, `data_collection`), so they run
inside the group repository's `Code/` folder. `mywork.py` installs them there and runs them in order:

```bash
cd aidan-carlisle-individual-project/Code
python mywork.py                  # list the steps
python mywork.py --install        # copy my scripts into ../../Code, apply shared_files.patch
python mywork.py --run all        # data -> curve -> regimes -> rolling -> kalman-check -> heston -> vol-test
```

Extra packages beyond the group's `Code/requirements.txt`: `numba` (the filters), `yfinance`.

## Files, in run order

| Order | File | Installed as | What it does |
|---|---|---|---|
| 1 | `fetch_extra_data.py` | `data_collection/` | Downloads WTI futures contracts 1-4 (EIA), deferred contracts (Yahoo), EIA inventories, CFTC positions |
| 2 | `kalman_curve.py` | `input_models/curve/` | Schwartz-Smith two-factor model of the futures curve, fitted by maximum likelihood with a Kalman filter |
| 3 | `curve_eda.py` | `input_models/curve/` | Exploratory analysis of the curve (Samuelson effect, PCA, innovations) that motivated the respecification |
| 4 | `kalman_curve_v2.py` | `input_models/curve/` | Respecified models: a third (fast) factor, lagged realised-volatility scaling, separate measurement errors |
| 5 | `kim_curve.py` | `input_models/curve/` | Kim filter: the three-factor model with calm/stressed variance regimes; picks K3v |
| 6 | `kim_rolling.py` | `input_models/curve/` | Refits K3v on 2000 .. Y-2 for every walk-forward year, so its states are out of sample |
| 7 | `kalman_check.py` | `main_model/` | Test B: main model with vs without the K3v states (RMSE, Diebold-Mariano, Clark-West) |
| 8 | `heston_experiments.py` | `main_model/` | Main network with a Heston variance output layer vs free outputs; HAR, GARCH, naive benchmarks |
| 9 | `kim_vol_test.py` | `input_models/curve/` | Test A: K3v as a volatility forecaster vs HAR, GARCH and the networks (QLIKE) |
| - | `shared_files.patch` | | My additions to the shared `main_model/data.py`, `main_model/rolling_select.py`, `config.yaml` (the `kalman` inputs and modifier) |
| - | `mywork.py` | | Installs and runs all of the above |

## Saved results (`results/`)

| Folder | From | Contents |
|---|---|---|
| `curve_rolling/` | `kim_rolling.py` | Fit statistics per refit (`fits.csv`) and the filtered weekly states of every refit |
| `kalman_check.md/.csv` | `kalman_check.py` | Test B: RMSE with and without the curve states, by year and horizon |
| `heston_experiments/` | `heston_experiments.py` | Neural Heston vs free heads vs benchmarks (QLIKE), pooled and by year |
| `vol_test/` | `kim_vol_test.py` | Test A: K3v vs every benchmark (QLIKE), pooled and by year |
