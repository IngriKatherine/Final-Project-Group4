"""
mywork.py: runs my part of the Group 4 project (Constantine Zhang) in order, with one command.

My scripts are in this Code folder (see README.md). They import shared project modules
(main_model, input_models, data_collection), so this file must be run from the group repository's
Code/ folder, or pointed at it with --code-dir.

    python mywork.py                      # list the steps and what each one does (runs nothing)
    python mywork.py --run chart-ablation # run one step
    python mywork.py --run all            # run every step of the main-model work, in order
    python mywork.py --run all --dry-run  # print the commands without running them

Steps (main model, current repository layout)
    charts          draw the 32 x 60 chart image for every day       data_collection.build_charts
                    (team script by Ingri, built on my imaging code)
    chart-ablation  main model with and without the chart branch     main_model.chart_ablation
    experiments     OHLCV numbers and TDNN long memory variants       main_model.experiments
    comparisons     satellite / AIS / chart inputs, LSTM vs TDNN,     main_model.run_comparisons
                    three validation designs (six setups)
    final           the final choice: TDNN, supply inputs as levels   main_model.input_ablation

Step image-cnn (first phase of the project, old repository layout)
    09_image_cnn.py, 22_image_cnn_feature.py, 23_cra_cnn_feature.py, 24_rnn_cnn_feature.py
    These need the old `oilfc` package, which is no longer on the main branch. They run only if
    --code-dir points at a checkout of commit dfce314 (branch constantine-backup), for example:
        git worktree add ../group4-old dfce314
        python mywork.py --run image-cnn --code-dir ../group4-old/Code

Every step skips runs that are already finished (the scripts cache their results); add --force to
retrain. Run times on a laptop CPU: chart-ablation about 1 hour, comparisons several hours.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

STEPS = {
    "charts": {
        "what": "Draw the chart image for every day (team script, uses my imaging code)",
        "cmds": [["-m", "data_collection.build_charts"]],
        "layout": "main",
    },
    "chart-ablation": {
        "what": "Train the main model with and without the chart branch (3 seeds), plus blank charts",
        "cmds": [["-m", "main_model.chart_ablation"]],
        "layout": "main",
    },
    "experiments": {
        "what": "Chart information as OHLCV numbers, and the TDNN long memory, against the reference",
        "cmds": [["-m", "main_model.experiments"]],
        "layout": "main",
    },
    "comparisons": {
        "what": "Input comparisons under six setups (LSTM/TDNN x three validation designs)",
        "cmds": [["-m", "main_model.run_comparisons"]],
        "layout": "main",
    },
    "final": {
        "what": "The final configuration: TDNN long memory, satellite supply inputs as levels",
        "cmds": [["-m", "main_model.input_ablation", "--long-memory", "tdnn", "--supply", "level"]],
        "layout": "main",
    },
    "image-cnn": {
        "what": "Replication of Ren et al. (2024) and the CNN probability as an LSTM input (old layout)",
        "cmds": [["09_image_cnn.py"], ["09_image_cnn.py", "--retrain", "yearly"],
                 ["22_image_cnn_feature.py"], ["23_cra_cnn_feature.py"], ["24_rnn_cnn_feature.py"]],
        "layout": "old",
    },
}
MAIN_ORDER = ["charts", "chart-ablation", "experiments", "comparisons", "final"]
FORCE_OK = {"chart-ablation", "experiments", "comparisons", "final", "image-cnn"}


def check_layout(code: Path, layout: str) -> str | None:
    """Return a reason the step cannot run in this folder, or None if it can."""
    if layout == "main" and not (code / "main_model").is_dir():
        return f"{code} has no main_model/ folder: run from the group repository's Code/ folder."
    if layout == "old" and not ((code / "oilfc").is_dir() and (code / "09_image_cnn.py").exists()):
        return (f"{code} is not the old project layout (needs oilfc/ and 09_image_cnn.py). "
                "See the image-cnn note at the top of mywork.py.")
    return None


def run_step(name: str, code: Path, force: bool, dry: bool) -> None:
    step = STEPS[name]
    print(f"\n=== {name}: {step['what']}")
    problem = check_layout(code, step["layout"])
    if problem:
        raise SystemExit(f"cannot run {name}: {problem}")
    for args in step["cmds"]:
        cmd = [sys.executable, *args] + (["--force"] if force and name in FORCE_OK else [])
        print("   $ python " + " ".join(cmd[1:]))
        if dry:
            continue
        t0 = time.time()
        result = subprocess.run(cmd, cwd=code)
        if result.returncode != 0:
            raise SystemExit(f"{name} stopped: '{' '.join(args)}' exited with code {result.returncode}")
        print(f"   done in {(time.time() - t0) / 60:.1f} min")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run Constantine Zhang's part of the Group 4 project.")
    ap.add_argument("--run", choices=["all", *STEPS], help="step to run; 'all' runs the main-model steps in order")
    ap.add_argument("--code-dir", default=".", help="the group repository's Code/ folder (default: here)")
    ap.add_argument("--force", action="store_true", help="retrain runs that are already finished")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    a = ap.parse_args(argv)

    code = Path(a.code_dir).resolve()
    if not a.run:
        print("Steps (python mywork.py --run <step>):")
        for name, step in STEPS.items():
            print(f"  {name:15s} {step['what']}")
        print("  all             charts, chart-ablation, experiments, comparisons, final")
        return
    for name in (MAIN_ORDER if a.run == "all" else [a.run]):
        run_step(name, code, a.force, a.dry_run)
    if a.dry_run:
        print("\nDry run: nothing was run.")
    else:
        print("\nFinished. Results are in Code/results/ (one folder per experiment, each with a summary.md).")


if __name__ == "__main__":
    main()
