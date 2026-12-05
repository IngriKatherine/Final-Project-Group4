"""
Fit the futures-basis models on the main model's split and compare them with the main model and the
random walk on the same origins (validation 2025, test 2026), horizons and USD performance indices.

The main model's forecasts are read from results/chart_ablation/predictions (3 seeds, averaged as in
results/chart_ablation/summary.md); nothing of the main model is retrained here.

Outputs (Code/results/futures_basis/)
  metrics.csv / summary.md   RMSE, MAE, MAPE, directional accuracy, gain vs the RW, per split and horizon
  tests.csv                  Clark-West vs the RW (Holm over the proposed models), Diebold-Mariano pairs
  predictions.csv.gz         every forecast (LSTM: per seed and the seed mean)
  runs.json                  ridge alphas and coefficients, LSTM best epochs
  rmse_vs_rw.png

Usage (from Code/):
    python -m futures_basis.run
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from futures_basis.data import load_frame, make_targets
from futures_basis.evaluate import clark_west, diebold_mariano, holm, scores
from futures_basis.models import fit_ridge, lstm_forecasts
from main_model.model import get_device
from project import load_config, path, save_json

SPLITS = ("val", "test")
LABELS = {
    "random_walk": "Random walk",
    "main_no_chart": "Main model, no chart (team)",
    "main_with_chart": "Main model, with chart (team)",
    "futures_forecast": "Futures price as forecast",
    "ridge_basis": "Basis ridge (proposed)",
    "ridge_basis_ma5": "Smoothed-basis ridge (sensitivity)",
    "lstm_returns": "LSTM, returns only (control)",
    "lstm_basis": "Economic LSTM, returns + basis (proposed)",
}
PROPOSED = ("ridge_basis", "lstm_basis")
DM_PAIRS = [("lstm_basis", "lstm_returns"), ("lstm_basis", "main_no_chart"), ("ridge_basis", "main_no_chart"),
            ("lstm_basis", "ridge_basis"), ("ridge_basis_ma5", "ridge_basis")]


def origins(T) -> dict:
    """The main model's evaluation origins: split rows with at least one target."""
    return {s: (r := T.rows(s))[~np.isnan(T.y[r]).all(1)] for s in SPLITS}


def ridge_forecasts(frame, T, cfg, column: str, orig: dict) -> tuple[dict, list]:
    rc, clip = cfg["futures_basis"]["ridge"], cfg["futures_basis"]["clip_sd"]
    x = frame[column].to_numpy(float)
    start = pd.Timestamp(cfg["split"]["train_end"]) - pd.DateOffset(years=rc["train_years"]) + pd.Timedelta(days=1)
    out = {s: np.full((len(orig[s]), len(T.horizons)), np.nan) for s in SPLITS}
    info = []
    for j, h in enumerate(T.horizons):
        tr = T.rows("train", j)
        tr = tr[(T.dates[tr] >= start) & ~np.isnan(x[tr])]
        va = T.rows("val", j)
        f, inf = fit_ridge(x[tr], T.y[tr, j], x[va], T.y[va, j], rc["alphas"], clip)
        info.append({"feature": column, "horizon": h, "n_train": len(tr),
                     "train_from": str(T.dates[tr[0]].date()), "train_to": str(T.dates[tr[-1]].date()), **inf})
        for s in SPLITS:
            out[s][:, j] = f(x[orig[s]])
    return out, info


def main_model_forecasts(cfg, T, orig: dict) -> dict:
    """Seed forecasts of the main model (chart ablation), standardised outputs -> log returns with the
    training mean and standard deviation, as main_model.data.Prepared.returns."""
    train = T.rows("train")
    ym, ys = np.nanmean(T.y[train], 0), np.nanstd(T.y[train], 0)
    out = {}
    for variant in ("no_chart", "with_chart"):
        seeds = {s: [] for s in SPLITS}
        for k in range(3):
            z = np.load(path(cfg, "results_dir", "chart_ablation", "predictions", f"{variant}_s{k}.npz"))
            for s in SPLITS:
                if len(z[s]) != len(orig[s]):
                    raise SystemExit(f"{variant}_s{k}: {len(z[s])} {s} origins, expected {len(orig[s])}")
                seeds[s].append(z[s] * ys + ym)
        out[f"main_{variant}"] = {s: np.stack(v) for s, v in seeds.items()}
    return out


def evaluate(forecasts: dict, T, orig: dict):
    metric_rows, test_rows = [], []
    for s in SPLITS:
        r = orig[s]
        for j, h in enumerate(T.horizons):
            ok = ~np.isnan(T.y[r, j])
            base, true = T.price[r][ok], T.true_price[r, j][ok]
            price = {m: base * np.exp(f[s].mean(0)[ok, j] if f[s].ndim == 3 else f[s][ok, j])
                     for m, f in forecasts.items()}
            for m, f in forecasts.items():
                row = {"split": s, "model": m, "label": LABELS[m], "horizon": h,
                       **scores(base, true, np.log(price[m] / base))}
                if f[s].ndim == 3:
                    row["seed_rmse_std"] = float(np.std([scores(base, true, f[s][k, ok, j])["rmse_usd"]
                                                         for k in range(len(f[s]))]))
                metric_rows.append(row)
                if m != "random_walk":
                    test_rows.append({"split": s, "horizon": h, "test": f"CW: {m} vs random_walk",
                                      "family": "proposed" if m in PROPOSED else "other",
                                      **clark_west(true, base, price[m], h)})
            for a, b in DM_PAIRS:
                test_rows.append({"split": s, "horizon": h, "test": f"DM: {a} vs {b}", "family": "pair",
                                  **diebold_mariano(true, price[a], price[b], h)})
    metrics, tests = pd.DataFrame(metric_rows), pd.DataFrame(test_rows)
    tests["CW_p_holm"] = np.nan
    for s in SPLITS:
        fam = (tests.split == s) & (tests.family == "proposed")
        tests.loc[fam, "CW_p_holm"] = holm(tests.loc[fam, "CW_p_value"].to_numpy())
    return metrics, tests


def prediction_table(forecasts: dict, T, orig: dict) -> pd.DataFrame:
    parts = []
    for s in SPLITS:
        r = orig[s]
        for j, h in enumerate(T.horizons):
            ok = ~np.isnan(T.y[r, j])
            base = T.price[r][ok]
            for m, f in forecasts.items():
                seeds = [(-1, f[s].mean(0))] + list(enumerate(f[s])) if f[s].ndim == 3 else [(-1, f[s])]
                for k, p in seeds:
                    parts.append(pd.DataFrame({"split": s, "model": m, "seed": k, "horizon": h,
                                               "origin": T.dates[r][ok], "target_date": T.target_dates[r, j][ok],
                                               "base_price": base, "true_price": T.true_price[r, j][ok],
                                               "pred_price": base * np.exp(p[ok, j])}))
    return pd.concat(parts, ignore_index=True)


def write_summary(metrics: pd.DataFrame, tests: pd.DataFrame, info: dict, file):
    m = metrics.copy()
    m["model"] = m["label"]
    cols = ["split", "model", "horizon", "n", "rmse_usd", "mae_usd", "dir_acc", "rmse_gain_pct", "R2_oos_vs_RW"]
    t = tests[tests.family != "other"].drop(columns="family")
    lines = [
        "# Futures-basis models vs the main model and the random walk",
        "",
        "Same data (Data/processed/levels.csv), split (train to 2024, validation 2025, test 2026), horizons and "
        "USD performance indices as the main model. Ridge alpha and LSTM best epoch were chosen on validation, as "
        "the main model's best epoch. Main model: results/chart_ablation forecasts, 3 seeds averaged. "
        f"LSTMs: seeds {info['lstm_seeds']}, averaged. 2025 and 2026 were already seen in earlier project work: "
        "these are consistency checks, not untouched tests.",
        "",
        m[cols].round(4).to_markdown(index=False),
        "",
        "Clark-West vs the random walk (one-sided; Holm over the 6 tests of the proposed models per split) and "
        "Diebold-Mariano pairs (two-sided; negative DM = first model more accurate):",
        "",
        t.round(4).to_markdown(index=False),
        "",
    ]
    file.write_text("\n".join(lines))


def plot(metrics: pd.DataFrame, file):
    keep = [m for m in LABELS if m != "random_walk"]
    lo, hi = -6.0, 8.0                                 # the futures forecast's -15 to -23% at 1 day is clipped
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, s in zip(axes, SPLITS):
        d = metrics[(metrics.split == s) & metrics.model.isin(keep)]
        hs = sorted(d.horizon.unique())
        w = 0.8 / len(keep)
        for k, m in enumerate(keep):
            v = d[d.model == m].set_index("horizon").loc[hs, "rmse_gain_pct"].to_numpy()
            x = np.arange(len(hs)) + k * w
            ax.bar(x, np.clip(v, lo, hi), w, label=LABELS[m])
            for xi, vi in zip(x, v):
                if vi < lo:
                    ax.text(xi, lo + 0.2, f"{vi:.0f}", ha="center", fontsize=6, rotation=90, color="white")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylim(lo, hi)
        ax.set_xticks(np.arange(len(hs)) + 0.4 - w / 2, [f"h = {h}" for h in hs])
        ax.set_title(f"{s} ({'2025' if s == 'val' else '2026'})")
    axes[0].set_ylabel("RMSE gain vs random walk (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(file, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="futures_basis", help="folder name under Code/results (or an absolute path)")
    args = ap.parse_args()
    cfg = load_config()
    out_dir = Path(args.out) if Path(args.out).is_absolute() else path(cfg, "results_dir", args.out)
    if not Path(args.out).is_absolute() and Path(args.out).name != args.out:
        raise SystemExit("--out: give a folder name (no path separators) or an absolute path")
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = load_frame(cfg)
    T = make_targets(frame, cfg)
    orig = origins(T)
    print(f"{len(frame)} rows {frame.index[0].date()} .. {frame.index[-1].date()}; "
          + ", ".join(f"{s} {len(orig[s])} origins" for s in SPLITS))

    forecasts = {"random_walk": {s: np.zeros((len(orig[s]), len(T.horizons))) for s in SPLITS}}
    forecasts.update(main_model_forecasts(cfg, T, orig))
    basis = frame["basis"].to_numpy(float)
    forecasts["futures_forecast"] = {s: np.repeat(basis[orig[s], None], len(T.horizons), 1) for s in SPLITS}
    info = {"lstm_seeds": cfg["futures_basis"]["lstm"]["seeds"], "ridge": [], "lstm": {}}
    for name, col in (("ridge_basis", "basis"), ("ridge_basis_ma5", "basis_ma5")):
        forecasts[name], inf = ridge_forecasts(frame, T, cfg, col, orig)
        info["ridge"] += inf

    device = get_device()
    for name, feats in (("lstm_returns", ["r1"]), ("lstm_basis", ["r1", "basis"])):
        print(f"{name} on {device}: inputs {feats}")
        f, inf = lstm_forecasts(frame, T, feats, cfg, device)
        lead = {s: len(orig[s]) - f[s].shape[1] for s in SPLITS}          # the main model's origins all have
        if any(lead.values()):                                            # a full lookback window
            raise SystemExit(f"{name}: origins without a full window {lead}")
        forecasts[name], info["lstm"][name] = f, inf

    forecasts = {m: forecasts[m] for m in LABELS}
    metrics, tests = evaluate(forecasts, T, orig)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    tests.to_csv(out_dir / "tests.csv", index=False)
    prediction_table(forecasts, T, orig).to_csv(out_dir / "predictions.csv.gz", index=False,
                                                compression={"method": "gzip", "mtime": 0})
    save_json(info, out_dir / "runs.json")
    write_summary(metrics, tests, info, out_dir / "summary.md")
    plot(metrics, out_dir / "rmse_vs_rw.png")
    show = metrics.pivot_table(index=["split", "label"], columns="horizon", values="rmse_gain_pct", sort=False)
    print("\nRMSE gain vs the random walk (%)\n" + show.round(2).to_string())
    print(f"\n-> {out_dir}")


if __name__ == "__main__":
    main()
