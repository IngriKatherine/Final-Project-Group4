"""
10_regimes.py  -  Markov-switching volatility regimes of the oil price (price only)

Hamilton (1989) Markov-switching model on daily log returns of the target
(WTI by default, config data.target):

    r_t = mu_{S_t} + sigma_{S_t} * e_t,     e_t ~ N(0, 1)
    S_t in {calm, stressed},   P(S_t = j | S_{t-1} = i) = p_ij

The two regimes differ mainly in volatility. The model answers three questions:
  1. When was the oil market in a stressed regime (2008, 2014-16, 2020, 2022, ...)?
  2. Are the forecast errors of every model concentrated in the stressed regime?
  3. (later) Do satellite supply measures move with the switch? The filtered
     probability exported here is the series the satellite event study uses.

No look-ahead
  * Parameters are estimated on TRAINING returns only (dates <= split.train_end).
  * The Hamilton filter is then run over the whole sample with those fixed
    parameters. The FILTERED probability P(S_t = stressed | r_1..r_t) uses data up to
    day t only, so it is safe as a forecasting input and for labelling test origins.
  * The SMOOTHED probability P(S_t | r_1..r_T) uses the whole sample, including the
    future. It is written for description and figures only; never use it as a feature.

Errors by regime
  Every test-period forecast file (random walk, ARIMA, ARIMAX, LSTM/GRU per input set,
  seed-averaged) is split by the regime at its ORIGIN date (filtered P > 0.5, known
  when the forecast is made). Reported per regime: n, RMSE, RMSE relative to the random
  walk, share of the model's total squared error, and a Diebold-Mariano test against
  the random walk. Stressed days come in contiguous episodes, but the DM variance on a
  regime subset is still approximate; read it as a guide, not an exact p-value.

Outputs
  results/regimes/regime_probs.csv             date, return, p_stress_filtered, p_stress_smoothed
  results/tables/regimes_params.csv / .md      regime means, vols, transition matrix, durations
  results/tables/regime_episodes.csv           stressed episodes (filtered P > 0.5, >= min_days)
  results/tables/errors_by_regime.csv / .md    test errors of every model, calm vs stressed
  results/figures/regimes_<target>.png         price with stressed periods shaded + P(stressed)

Usage
  python 10_regimes.py
  python 10_regimes.py --regimes 3        # three regimes (calm / normal / stressed)
  python 10_regimes.py --fit-end val      # estimate on train + validation instead
"""
from __future__ import annotations

import argparse
import re
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from oilfc.data import load_levels
from oilfc.metrics import diebold_mariano, rmse
from oilfc.utils import load_config, path, save_json

TRADING_DAYS = 252
MIN_EPISODE_DAYS = 5          # shorter stressed spells are listed as noise, not episodes


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def apply_price_policy(price: pd.Series, cfg: dict) -> pd.Series:
    """Re-apply data.negative_price_policy to prices at or below data.min_price.

    A levels.csv made with the old "clip" policy holds WTI = 1.00 on 2020-04-20, a
    -290% log return that no Gaussian regime can produce: the Hamilton filter
    underflows and every later probability becomes NaN. Applying the policy the
    config declares keeps this script correct whichever levels.csv is on disk.
    """
    d = cfg["data"]
    bad = price <= d["min_price"]
    if not bad.any() or d["negative_price_policy"] in ("clip", "keep"):
        return price
    print(f"[note] {int(bad.sum())} price(s) <= {d['min_price']} in levels.csv "
          f"({', '.join(str(x.date()) for x in price.index[bad])}); applying "
          f"negative_price_policy = '{d['negative_price_policy']}' from config.yaml")
    if d["negative_price_policy"] == "drop":
        return price[~bad]
    return price.mask(bad).interpolate(method="time")


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
def fit_regimes(r: pd.Series, fit_end: pd.Timestamp, k: int, seed: int):
    """Fit on r[:fit_end]; filter and smooth the whole sample with those parameters."""
    r_fit = r[r.index <= fit_end]
    np.random.seed(seed)                                   # search_reps draws random starts
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # EM/BFGS convergence chatter
        res_fit = MarkovRegression(r_fit, k_regimes=k, trend="c",
                                   switching_variance=True).fit(search_reps=20, disp=False)
        full = MarkovRegression(r, k_regimes=k, trend="c", switching_variance=True)
        filt = full.filter(res_fit.params)
        smooth = full.smooth(res_fit.params)
    return res_fit, filt, smooth


def regime_table(res_fit, k: int) -> tuple[pd.DataFrame, list[int]]:
    """Per-regime parameters, ordered from calmest to most volatile."""
    p = res_fit.params
    sig2 = np.array([p[f"sigma2[{i}]"] for i in range(k)])
    order = list(np.argsort(sig2))                         # order[0] = calmest
    P = res_fit.regime_transition                          # P[j, i] = P(S_t = j | S_{t-1} = i)
    P = P[:, :, 0] if P.ndim == 3 else P
    names = regime_names(k)
    rows = []
    for rank, i in enumerate(order):
        stay = float(P[i, i])
        rows.append({
            "regime": names[rank],
            "mean_daily_ret_pct": float(p[f"const[{i}]"]),
            "daily_vol_pct": float(np.sqrt(sig2[i])),
            "annual_vol_pct": float(np.sqrt(sig2[i] * TRADING_DAYS)),
            "p_stay": stay,
            "expected_duration_days": 1.0 / (1.0 - stay) if stay < 1 else np.inf,
            **{f"p_to_{names[r2]}": float(P[j, i]) for r2, j in enumerate(order)},
        })
    return pd.DataFrame(rows), order


def regime_names(k: int) -> list[str]:
    return {2: ["calm", "stressed"], 3: ["calm", "normal", "stressed"]}.get(
        k, [f"regime{i}" for i in range(k)])


def episodes(p_stress: pd.Series, min_days: int) -> pd.DataFrame:
    """Contiguous runs with filtered P(stressed) > 0.5."""
    on = p_stress > 0.5
    run_id = (on != on.shift()).cumsum()
    rows = []
    for _, g in p_stress[on].groupby(run_id[on]):
        if len(g) >= min_days:
            rows.append({"start": g.index[0].date(), "end": g.index[-1].date(),
                         "business_days": len(g), "mean_p_stress": round(float(g.mean()), 3)})
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Errors by regime
# -----------------------------------------------------------------------------
MAIN_RUN = re.compile(r"^(lstm|gru|rslstm|rsgru)_(price_only|all|shap_selected|price_regime|all_regime|shap_regime)"
                      r"_h(\d+)_s\d+\.csv$")
BASELINE = re.compile(r"^baseline_(rw|arima|arimax)_h(\d+)\.csv$")
LABELS = {"rw": "Random walk", "arima": "ARIMA", "arimax": "ARIMAX", "lstm": "LSTM", "gru": "GRU",
          "rslstm": "RS-LSTM", "rsgru": "RS-GRU"}


def load_forecasts(pred_dir) -> dict[tuple[str, str, int], pd.DataFrame]:
    """{(model, inputs, h): frame indexed by origin_date with true/pred/base price}.
    LSTM/GRU forecasts are averaged over seeds; ablation runs are skipped."""
    groups: dict[tuple[str, str, int], list[pd.DataFrame]] = {}
    for f in sorted(pred_dir.glob("*.csv")):
        if m := BASELINE.match(f.name):
            key = (LABELS[m[1]], "all" if m[1] == "arimax" else "price_only", int(m[2]))
        elif m := MAIN_RUN.match(f.name):
            key = (LABELS[m[1]], m[2], int(m[3]))
        else:
            continue
        df = pd.read_csv(f, parse_dates=["origin_date", "target_date"]).set_index("origin_date")
        groups.setdefault(key, []).append(df)
    out = {}
    for key, dfs in groups.items():
        base = dfs[0][["target_date", "base_price", "true_price"]].copy()
        base["pred_price"] = pd.concat([d["pred_price"] for d in dfs], axis=1).mean(axis=1)
        base["n_seeds"] = len(dfs)
        out[key] = base
    return out


def errors_by_regime(forecasts, p_filt: pd.Series, names: list[str], order_regime) -> pd.DataFrame:
    rows = []
    for h in sorted({k[2] for k in forecasts}):
        rw = forecasts.get(("Random walk", "price_only", h))
        if rw is None:
            continue
        for (model, inputs, hh), df in sorted(forecasts.items(), key=lambda kv: kv[0]):
            if hh != h:
                continue
            idx = df.index.intersection(rw.index).intersection(order_regime.index)
            d, b = df.loc[idx], rw.loc[idx]
            reg = order_regime.loc[idx]
            sq = (d["true_price"] - d["pred_price"]) ** 2
            for name in names + ["all"]:
                m = np.ones(len(idx), bool) if name == "all" else (reg == name).to_numpy()
                if m.sum() < 10:
                    continue
                y, yh, yb = d["true_price"].to_numpy()[m], d["pred_price"].to_numpy()[m], b["pred_price"].to_numpy()[m]
                row = {"horizon": h, "regime": name, "model": model, "inputs": inputs,
                       "n_seeds": int(df["n_seeds"].iloc[0]), "n": int(m.sum()),
                       "RMSE": rmse(y, yh), "RMSE_vs_RW": rmse(y, yh) / rmse(y, yb),
                       "share_of_sq_error": float(sq.to_numpy()[m].sum() / sq.sum())}
                if model != "Random walk":
                    dm = diebold_mariano(y, yh, yb, h=h)
                    row.update(DM_vs_RW=dm["DM"], DM_p=dm["p_value"])
                rows.append(row)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Figure
# -----------------------------------------------------------------------------
INK, INK2, GRID, ACCENT, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#eb6834", "#fcfcfb"


def plot(price: pd.Series, p_filt: pd.Series, cfg: dict, target: str, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]}, facecolor=SURFACE)
    on = (p_filt > 0.5).reindex(price.index).fillna(False).to_numpy()
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        ax.fill_between(price.index, 0, 1, where=on, transform=ax.get_xaxis_transform(),
                        color=ACCENT, alpha=0.16, lw=0, step="mid")
        for lab, d in (("train end", cfg["split"]["train_end"]), ("validation end", cfg["split"]["val_end"])):
            ax.axvline(pd.Timestamp(d), color=INK2, lw=0.8, ls="--")
        ax.grid(axis="y", color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)

    ax1.plot(price.index, price.values, color=INK, lw=1.0)
    ax1.set_ylabel(f"{target} spot, USD/bbl", color=INK2, fontsize=9)
    ax1.set_title(f"{target}: stressed-volatility regime (shaded where filtered P(stressed) > 0.5)",
                  loc="left", color=INK, fontsize=10)
    top = ax1.get_ylim()[1]
    for lab, d in (("validation", cfg["split"]["train_end"]), ("test", cfg["split"]["val_end"])):
        ax1.text(pd.Timestamp(d), top, f" {lab} →", color=INK2, fontsize=7.5, va="top")
    ax1.text(price.index[0], top, "train (parameters estimated here)", color=INK2, fontsize=7.5, va="top")
    ax2.plot(p_filt.index, p_filt.values, color=ACCENT, lw=1.0)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("P(stressed)\nfiltered", color=INK2, fontsize=9)
    fig.text(0.01, 0.005, "Markov-switching model fitted on training data only; probabilities use data up to each day.",
             color=INK2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regimes", type=int, default=2, help="number of regimes (2 or 3)")
    ap.add_argument("--fit-end", choices=["train", "val"], default="train",
                    help="estimate parameters on train only (default) or train + validation")
    args = ap.parse_args()

    cfg = load_config()
    target = cfg["data"]["target"]
    levels = load_levels(cfg)
    price = levels[target].dropna()
    price = apply_price_policy(price, cfg)
    r = (100 * np.log(price).diff()).dropna().rename("ret_pct")
    r.index = pd.DatetimeIndex(r.index)
    fit_end = pd.Timestamp(cfg["split"]["train_end" if args.fit_end == "train" else "val_end"])
    k = args.regimes

    res_fit, filt, smooth = fit_regimes(r, fit_end, k, cfg["seed"])
    for name, probs in (("filtered", filt.filtered_marginal_probabilities),
                        ("smoothed", smooth.smoothed_marginal_probabilities)):
        bad = ~np.isfinite(probs.to_numpy()).all(axis=1)
        if bad.any():
            raise RuntimeError(f"{name} probabilities break down from {r.index[bad.argmax()].date()} "
                               f"(return {r.iloc[bad.argmax()]:.1f}%): check the price series there")
    params, order = regime_table(res_fit, k)
    names = regime_names(k)
    stressed = order[-1]
    p_filt = filt.filtered_marginal_probabilities[stressed].rename("p_stress_filtered")
    p_smooth = smooth.smoothed_marginal_probabilities[stressed].rename("p_stress_smoothed")
    regime_t = pd.Series(np.array(names)[np.argsort(order)][
        np.argmax(filt.filtered_marginal_probabilities.to_numpy(), axis=1)], index=r.index, name="regime_filtered")

    # --- write --------------------------------------------------------------------
    rdir = path(cfg, "results_dir", "regimes")
    rdir.mkdir(parents=True, exist_ok=True)
    tdir = path(cfg, "results_dir", "tables")
    pd.concat([r, p_filt, p_smooth, regime_t], axis=1).rename_axis("date").to_csv(rdir / "regime_probs.csv")

    params.to_csv(tdir / "regimes_params.csv", index=False)
    fit_info = {"target": target, "k_regimes": k, "fit_start": str(r.index[0].date()),
                "fit_end": str(min(fit_end, r.index[-1]).date()), "n_fit": int((r.index <= fit_end).sum()),
                "loglik": float(res_fit.llf), "aic": float(res_fit.aic), "bic": float(res_fit.bic)}
    save_json(fit_info, rdir / "fit_info.json")
    (tdir / "regimes_params.md").write_text(
        f"Markov-switching model, {target} daily log returns (%), fitted {fit_info['fit_start']} to "
        f"{fit_info['fit_end']} (n = {fit_info['n_fit']}), log-likelihood {fit_info['loglik']:.1f}\n\n"
        + params.round(4).to_markdown(index=False) + "\n")

    eps = episodes(p_filt, MIN_EPISODE_DAYS)
    eps.to_csv(tdir / "regime_episodes.csv", index=False)

    forecasts = load_forecasts(path(cfg, "results_dir", "predictions"))
    err = errors_by_regime(forecasts, p_filt, names, regime_t)
    if not err.empty:
        err.to_csv(tdir / "errors_by_regime.csv", index=False)
        show = err.copy()
        show["model"] = show["model"] + " / " + show["inputs"]
        cols = ["horizon", "regime", "model", "n", "RMSE", "RMSE_vs_RW", "share_of_sq_error", "DM_vs_RW", "DM_p"]
        (tdir / "errors_by_regime.md").write_text(show[cols].round(3).to_markdown(index=False) + "\n")

    plot(price, p_filt, cfg, target, path(cfg, "results_dir", "figures", f"regimes_{target.lower()}.png"))

    # --- console summary ------------------------------------------------------------
    print(f"\nFitted on {fit_info['fit_start']} .. {fit_info['fit_end']} ({fit_info['n_fit']} days)")
    print(params[["regime", "mean_daily_ret_pct", "annual_vol_pct", "p_stay", "expected_duration_days"]]
          .round(3).to_string(index=False))
    test = regime_t[regime_t.index > pd.Timestamp(cfg["split"]["val_end"])]
    print("\nShare of days per regime (filtered):")
    for lab, sub in (("train", regime_t[regime_t.index <= pd.Timestamp(cfg["split"]["train_end"])]),
                     ("test", test)):
        print(f"  {lab:5}", sub.value_counts(normalize=True).round(3).to_dict())
    print(f"\n{len(eps)} stressed episodes of >= {MIN_EPISODE_DAYS} days -> {tdir / 'regime_episodes.csv'}")
    if not err.empty:
        print(f"errors by regime -> {tdir / 'errors_by_regime.md'}")


if __name__ == "__main__":
    main()
