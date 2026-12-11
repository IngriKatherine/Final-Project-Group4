"""
Does adding the K3v futures-curve states (rolling_select modifier "kalman") help a base model?

For each base model B the candidate B__kalman is compared with B on the rolling years 2019-2025 (the
same runs rolling_select ranks; forecasts averaged over the seeds). Per horizon:
  RMSE       pooled over the rolling years, and the change in % (negative = kalman better)
  years      in how many of the 7 years B__kalman has the lower RMSE
  DM         Diebold-Mariano on the pooled squared errors (main_model/significance.py); with kalman
             as forecast 1, a negative statistic favours kalman
  CW         Clark-West, B nested in B__kalman (the states are extra inputs); one-sided
  p (Holm)   both p-values Holm-adjusted over the 3 horizons
Also the rolling_select score (mean RMSE over years and horizons) of both.

2026 is not touched (as in rolling_select, it is only the final check).

Usage (from Code/), after the runs:
    python -u -m main_model.rolling_select --group kalman --base supply_level_layer_tdnn growth_layer_tdnn
    python -m main_model.kalman_check --base supply_level_layer_tdnn growth_layer_tdnn
Output: Code/results/rolling_select/kalman_check.csv, kalman_check.md
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from main_model.rolling_select import ROLLING_YEARS, SEP, load, out
from main_model.significance import clark_west, diebold_mariano, holm
from project import load_config


def errors(f: dict, j: int):
    ok = f["ok"][:, j]
    return f["true"][ok, j], f["base"][ok] * np.exp(f["ret"][ok, j])


def compare(cfg: dict, base: str, years: list[int], seeds: list[int]) -> pd.DataFrame:
    cand = f"{base}{SEP}kalman"
    rows = []
    per = {y: (load(cfg, base, y, seeds), load(cfg, cand, y, seeds)) for y in years}
    missing = [y for y, (a, b) in per.items() if a is None or b is None]
    if missing:
        raise SystemExit(f"{base}: runs missing for {missing}")
    horizons = per[years[0]][0]["horizons"]
    for j, h in enumerate(horizons):
        ys, pb, pk, wins, rm_b, rm_k = [], [], [], 0, [], []
        for y in years:
            fb, fk = per[y]
            assert np.array_equal(fb["dates"], fk["dates"]), f"{base} {y}: different origins"
            t, b = errors(fb, j)
            _, k = errors(fk, j)
            eb, ek = np.sqrt(np.mean((t - b) ** 2)), np.sqrt(np.mean((t - k) ** 2))
            wins += ek < eb
            rm_b.append(eb), rm_k.append(ek)
            ys.append(t), pb.append(b), pk.append(k)
        t, b, k = map(np.concatenate, (ys, pb, pk))
        dm = diebold_mariano(t, k, b, h)
        cw = clark_west(t, b, k, h)
        rb, rk = np.sqrt(np.mean((t - b) ** 2)), np.sqrt(np.mean((t - k) ** 2))
        rows.append({"base": base, "horizon": h, "rmse_base": rb, "rmse_kalman": rk,
                     "change_pct": 100 * (rk / rb - 1), "years_better": f"{wins}/{len(years)}",
                     "score_base": np.mean(rm_b), "score_kalman": np.mean(rm_k),
                     "DM": dm["DM"], "DM_p": dm["p_value"], "CW": cw["CW"], "CW_p": cw["CW_p_value"],
                     **{f"{y}": 100 * (rm_k[i] / rm_b[i] - 1) for i, y in enumerate(years)}})
    t = pd.DataFrame(rows)
    t["DM_p_holm"], t["CW_p_holm"] = holm(t.DM_p), holm(t.CW_p)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--years", nargs="+", type=int, default=ROLLING_YEARS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    cfg = load_config()
    t = pd.concat([compare(cfg, b, a.years, a.seeds) for b in a.base], ignore_index=True)
    t.to_csv(out(cfg, "kalman_check.csv"), index=False)
    show = t[["base", "horizon", "rmse_base", "rmse_kalman", "change_pct", "years_better",
              "DM", "DM_p_holm", "CW", "CW_p_holm", *[str(y) for y in a.years]]].round(3)
    score = t.groupby("base")[["score_base", "score_kalman"]].mean()     # per-horizon year means -> over horizons
    score["change_pct"] = 100 * (score.score_kalman / score.score_base - 1)
    md = ["# K3v curve states as long-memory inputs (modifier `kalman`)\n",
          f"Rolling years {a.years[0]}-{a.years[-1]}, seeds {a.seeds} averaged. RMSE in USD/bbl. "
          "Change and per-year columns: % RMSE change with kalman (negative = better). "
          "DM negative favours kalman; CW one-sided for kalman. p-values Holm-adjusted over horizons.\n",
          show.to_markdown(index=False),
          "\n## rolling_select score (mean RMSE over years and horizons)\n", score.round(4).to_markdown()]
    out(cfg, "kalman_check.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
