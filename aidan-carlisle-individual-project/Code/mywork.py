"""
mywork.py: runs my part of the Group 4 project (Aidan Carlisle) in order, with one command.

My part: a state-space (Kalman filter) model of the WTI futures curve, tested two ways (as extra inputs
to the group's main forecasting network, and as a volatility forecaster), and a Heston output layer that
turns the main network into a volatility forecaster.

My scripts are in this Code folder (see README.md). They import the group's shared modules (project,
main_model, data_collection), so they run inside the group repository's Code/ folder. `--install` copies
them to the places they import from and applies shared_files.patch (my additions to main_model/data.py,
main_model/rolling_select.py and config.yaml):

    python mywork.py                               # list the steps (runs nothing)
    python mywork.py --install                     # copy my scripts into ../../Code and apply the patch
    python mywork.py --run curve                   # run one step
    python mywork.py --run all                     # every step, in order
    python mywork.py --run all --dry-run           # print the commands only
    python mywork.py --code-dir /path/to/Code ...  # a different group Code/ folder

Steps
    data          download the futures curve, inventories, CFTC positions        data_collection.fetch_extra_data
    curve         two-factor Schwartz-Smith Kalman model, curve EDA, respecified  input_models.curve.kalman_curve,
                  2/3-factor models with volatility scaling                          curve_eda, kalman_curve_v2
    regimes       Kim filter: three factors + calm/stressed regimes (4 specs)    input_models.curve.kim_curve
    rolling       K3v refitted for every walk-forward year (fit ends 2017-2024)  input_models.curve.kim_rolling
    kalman-check  main model with and without the curve states (test B)          main_model.rolling_select,
                                                                                    main_model.kalman_check
    heston        main network with Heston vs free variance outputs              main_model.heston_experiments
    vol-test      K3v as a volatility forecaster vs HAR, GARCH, networks (test A) input_models.curve.kim_vol_test

Run times on a laptop CPU: curve and regimes about 1 hour each (numba), rolling about 2 hours (8 fits,
run in parallel if you can), kalman-check and heston several hours (3 seeds x 8 years each; GPU helps).
Saved results of every step are in results/ next to this file.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CODE = HERE.parent.parent / "Code"          # the group repository's Code/ folder

# where each of my files lives in the group Code/ folder
PLACES = {
    "fetch_extra_data.py": "data_collection",
    "kalman_curve.py": "input_models/curve",
    "curve_eda.py": "input_models/curve",
    "kalman_curve_v2.py": "input_models/curve",
    "kim_curve.py": "input_models/curve",
    "kim_rolling.py": "input_models/curve",
    "kim_vol_test.py": "input_models/curve",
    "heston_experiments.py": "main_model",
    "kalman_check.py": "main_model",
}

BASES = ["supply_level_layer_tdnn", "growth_layer_tdnn", "in_level_deep_tdnn"]
FIT_ENDS = [str(y) for y in range(2017, 2025)]

STEPS = {
    "data": ("Download the WTI futures curve (EIA, Yahoo), inventories and CFTC positions",
             [["-m", "data_collection.fetch_extra_data"]]),
    "curve": ("Fit the Schwartz-Smith model, run the curve EDA, compare respecified models",
              [["-m", "input_models.curve.kalman_curve"],
               ["-m", "input_models.curve.curve_eda"],
               ["-m", "input_models.curve.kalman_curve_v2"]]),
    "regimes": ("Fit the four Kim-filter specifications and write the comparison",
                [["-m", "input_models.curve.kim_curve", "--spec", s] for s in ["M3v", "M3v3", "K3e", "K3v"]]
                + [["-m", "input_models.curve.kim_curve", "--report"]]),
    "rolling": ("Refit K3v on 2000 .. Y-2 for every walk-forward year",
                [["-m", "input_models.curve.kim_rolling", "--fit-end", e] for e in FIT_ENDS]
                + [["-m", "input_models.curve.kim_rolling", "--summary"]]),
    "kalman-check": ("Train the best base models with and without the curve states; compare (test B)",
                     [["-u", "-m", "main_model.rolling_select", "--group", "kalman", "--base", *BASES],
                      ["-m", "main_model.kalman_check", "--base", *BASES]]),
    "heston": ("Train the main network with a Heston and a free variance output layer",
               [["-u", "-m", "main_model.heston_experiments"]]),
    "vol-test": ("Score K3v as a volatility forecaster against HAR, GARCH and the networks (test A)",
                 [["-m", "input_models.curve.kim_vol_test"]]),
}


def install(code: Path) -> None:
    for f, sub in PLACES.items():
        dst = code / sub / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / f, dst)
        print(f"copied {f} -> {dst.relative_to(code.parent)}")
    (code / "input_models" / "curve" / "__init__.py").touch()
    patch = HERE / "shared_files.patch"
    check = subprocess.run(["git", "apply", "--check", str(patch)], cwd=code.parent, capture_output=True)
    if check.returncode == 0:
        subprocess.run(["git", "apply", str(patch)], cwd=code.parent, check=True)
        print("applied shared_files.patch")
    else:
        print("shared_files.patch not applied (already applied, or the shared files changed):")
        print(check.stderr.decode().strip())


def run_step(name: str, code: Path, dry: bool) -> None:
    what, cmds = STEPS[name]
    print(f"\n=== {name}: {what}")
    for c in cmds:
        cmd = [sys.executable, *c]
        print("  $ (cd {}) {}".format(code, " ".join(c)))
        if dry:
            continue
        t = time.time()
        subprocess.run(cmd, cwd=code, check=True)
        print(f"  done in {time.time() - t:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", choices=[*STEPS, "all"])
    ap.add_argument("--install", action="store_true", help="copy my scripts into the group Code/ folder")
    ap.add_argument("--code-dir", type=Path, default=DEFAULT_CODE)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    code = a.code_dir.resolve()
    if a.install:
        install(code)
    if not a.run:
        if not a.install:
            print(__doc__)
            for k, (what, _) in STEPS.items():
                print(f"  {k:13s} {what}")
        return
    if not (code / "project.py").exists():
        sys.exit(f"{code} is not the group's Code/ folder (no project.py); use --code-dir")
    for name in (STEPS if a.run == "all" else [a.run]):
        run_step(name, code, a.dry_run)


if __name__ == "__main__":
    main()
