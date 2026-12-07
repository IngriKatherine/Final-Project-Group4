"""
Run every input comparison in one go and write one overview across all of them.

Setups (each is one call of main_model/input_ablation.py):

  main_lstm     train 2006-2024, validate 2025, test 2026; LSTM long memory
                base, + satellite, + chart, + both, + AIS only
  main_tdnn     the same with the TDNN long memory
  fold2025_lstm rolling fold: train to 2023, validate 2024, test 2025; base and + satellite
  fold2025_tdnn the same with the TDNN
  multi_lstm    multi-year validation: train to 2021, validate 2022-2025, test 2026; base and + AIS only
                (the satellite image series start in 2023, so they cannot be trained with this cutoff)
  multi_tdnn    the same with the TDNN

Runs that are already finished are skipped, so the command can be stopped and started again.
After a change to the model or the data, pass --force (or move the old results folders away first):
otherwise the saved forecasts of the old model are reused.
Each setup writes its own folder under results/ (summary.md, metrics.csv, tests.csv, ...).

Overview (results/comparisons_overview.md): for every setup and version, R2 against the random walk in %
(positive = better than the random walk) on validation and test, the version that validation would choose,
and how that version does on the test year. RMSE in dollars differs a lot between years, so R2 against
the random walk is the measure that can be compared across setups.

Usage (from Code/):
    python -u -m main_model.run_comparisons                     # everything, seeds 0 1 2
    python -u -m main_model.run_comparisons --setups main_lstm multi_tdnn
    python -m main_model.run_comparisons --eval-only            # rebuild all tables from saved forecasts
    python -u -m main_model.run_comparisons --deep --interactions both
        every setup with deeper networks and interactions -> results/comparisons_overview_deep_iboth.md
        (and folders results/input_ablation*_deep_iboth*/), next to the plain results
    --supply level | growth sets the form of the satellite and AIS inputs (default: config.yaml)
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from main_model import input_ablation
from project import load_config, path

SETUPS = {
    "main_lstm": ["--long-memory", "lstm", "--variants", "base", "sat", "chart", "both", "ais"],
    "main_tdnn": ["--long-memory", "tdnn", "--variants", "base", "sat", "chart", "both", "ais"],
    "fold2025_lstm": ["--long-memory", "lstm", "--test-year", "2025", "--variants", "base", "sat"],
    "fold2025_tdnn": ["--long-memory", "tdnn", "--test-year", "2025", "--variants", "base", "sat"],
    "multi_lstm": ["--long-memory", "lstm", "--train-end", "2021", "--variants", "base", "ais"],
    "multi_tdnn": ["--long-memory", "tdnn", "--train-end", "2021", "--variants", "base", "ais"],
}
DESCRIBE = {
    "main_lstm": "LSTM · train to 2024, validate 2025, test 2026",
    "main_tdnn": "TDNN · train to 2024, validate 2025, test 2026",
    "fold2025_lstm": "LSTM · train to 2023, validate 2024, test 2025",
    "fold2025_tdnn": "TDNN · train to 2023, validate 2024, test 2025",
    "multi_lstm": "LSTM · train to 2021, validate 2022-2025, test 2026",
    "multi_tdnn": "TDNN · train to 2021, validate 2022-2025, test 2026",
}


def overview(folders: dict) -> str:
    rows, picks = [], []
    for setup, folder in folders.items():
        m = pd.read_csv(folder / "metrics.csv")
        m = m[m.model != "Random walk"]
        for model, g in m.groupby("model", sort=False):
            r = {"setup": setup, "version": model}
            for split in ("val", "test"):
                for _, x in g[g.split == split].iterrows():
                    r[f"{split} h{int(x.horizon)}"] = round(100 * x.R2_oos_vs_RW, 1)
            r["test h20 seed spread $"] = round(float(g[(g.split == "test") & (g.horizon == g.horizon.max())]
                                                     .seed_rmse_std.iloc[0]), 2)
            rows.append(r)
        val = m[m.split == "val"].groupby("model").rmse_usd.mean()       # same index as early stopping
        best = val.idxmin()
        t = m[(m.split == "test") & (m.model == best)].sort_values("horizon")
        picks.append({"setup": setup, "chosen on validation": best,
                      **{f"test h{int(h)}": round(100 * v, 1) for h, v in zip(t.horizon, t.R2_oos_vs_RW)},
                      "beats random walk on test at every horizon": bool((t.R2_oos_vs_RW > 0).all())})
    table = pd.DataFrame(rows)
    lines = ["# Input comparisons: overview", "",
             "R2 against the random walk in % (positive = better than the random walk), forecasts averaged "
             "over seeds. Validation and test years per setup:", ""]
    lines += [f"* **{s}**: {DESCRIBE[s]}" for s in folders]
    lines += ["", "## Every version", "", table.to_markdown(index=False), "",
              "## The version validation would choose, on its test year", "",
              pd.DataFrame(picks).to_markdown(index=False), "",
              "Significance tests for each setup are in its own summary.md. No R2 here is tested; "
              "differences of a few tenths of a percent are within seed noise.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setups", nargs="+", default=list(SETUPS), choices=list(SETUPS))
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="retrain finished runs (after a model or data change)")
    ap.add_argument("--deep", action="store_true", help="deeper networks in every setup")
    ap.add_argument("--interactions", choices=["feat", "layer", "both"], default=None)
    ap.add_argument("--supply", choices=["growth", "level"], default=None)
    args = ap.parse_args()
    extra = ((["--deep"] if args.deep else []) + (["--interactions", args.interactions] if args.interactions else [])
             + (["--supply", args.supply] if args.supply else []))
    suffix = (("_deep" if args.deep else "") + (f"_i{args.interactions}" if args.interactions else "")
              + (f"_supply{args.supply}" if args.supply else ""))

    folders = {}
    for setup in args.setups:
        t0 = time.time()
        print(f"\n{'=' * 100}\n{setup}: {DESCRIBE[setup]}\n{'=' * 100}", flush=True)
        argv = SETUPS[setup] + extra + ["--seeds", *args.seeds] + (["--eval-only"] if args.eval_only else []) + (["--force"] if args.force else [])
        folders[setup] = input_ablation.main(argv)
        print(f"{setup} done ({(time.time() - t0) / 60:.1f} min)", flush=True)

    text = overview(folders)
    if extra:
        text = text.replace("# Input comparisons: overview",
                            f"# Input comparisons: overview ({' '.join(extra)})", 1)
    f = path(load_config(), "results_dir", f"comparisons_overview{suffix}.md")
    f.write_text(text, encoding="utf-8")
    print("\n" + text + f"\n-> {f}")


if __name__ == "__main__":
    main()
