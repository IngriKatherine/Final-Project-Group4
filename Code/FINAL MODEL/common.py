"""Shared helpers for the FINAL MODEL scripts: config, paths, input sets, file layout."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FINAL_DIR = Path(__file__).resolve().parent
CODE_DIR = FINAL_DIR.parent
if str(CODE_DIR) not in sys.path:          # so `import oilfc` works from this folder
    sys.path.insert(0, str(CODE_DIR))

import oilfc.data as D  # noqa: E402
from oilfc.utils import load_config, load_json, override  # noqa: E402

RESULTS = FINAL_DIR / "results"
BASE_COLS = ["origin_date", "target_date", "base_price", "true_price", "pred_ret", "pred_price"]

# Hormuz supply inputs. They can be zero, so they enter as first differences (like rates).
SUPPLY_COLUMNS = ["HZ_SAT_FLOW_MBD", "HZ_SAT_ANCHOR_MBBL", "HZ_SAT_LARGE_N", "HZ_OBS_AGE_D", "HZ_AIS_FLOW_MBD"]
D.RATE_COLUMNS |= set(SUPPLY_COLUMNS)


def load_cfgs() -> tuple[dict, dict]:
    """(project cfg with this folder's data, end date and train/val split, final-model cfg).

    raw/processed data live in FINAL MODEL/data so ../data and ../results are never overwritten;
    results_dir stays ../results only so the SHAP input selection (results/shap) can be read.
    """
    with open(FINAL_DIR / "config_final.yaml") as f:
        fcfg = yaml.safe_load(f)
    rel = FINAL_DIR.name
    cfg = override(load_config(), **{
        "split.train_end": fcfg["split"]["train_end"],
        "split.val_end": fcfg["split"]["val_end"],
        "data.end_date": fcfg["data"]["end_date"],
        "paths.raw_dir": f"{rel}/data/raw",
        "paths.processed_dir": f"{rel}/data/processed",
    })
    return cfg, fcfg


def resolve_inputs(cfg: dict, name: str, h: int, columns: list[str]) -> list[str]:
    """Input-set name -> column list (target first). See config_final.yaml."""
    target = cfg["data"]["target"]
    supply = [c for c in SUPPLY_COLUMNS if c in columns]
    macro = [c for c in columns if c != target and c not in SUPPLY_COLUMNS]
    if name in ("shap", "shap_supply"):
        f = CODE_DIR / cfg["paths"]["results_dir"] / "shap" / f"selected_features_h{h}.json"
        shap = [c for c in load_json(f)["selected"] if c != target]
    sets = {"price_only": [], "macro": macro, "supply": supply, "all": macro + supply}
    if name in ("shap", "shap_supply"):
        sets["shap"] = shap
        sets["shap_supply"] = shap + supply
    if name not in sets:
        raise ValueError(f"unknown input set {name!r}; use one of price_only macro supply all shap shap_supply")
    if name in ("supply", "all", "shap_supply") and not supply:
        raise SystemExit("supply inputs missing from levels.csv - run f00_data.py on the machine with the satellite outputs")
    return [target] + sets[name]


def out(*parts: str) -> Path:
    p = RESULTS.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def member_name(m: dict) -> str:
    return f"{m['model']}_{m['inputs']}"


def base_file(m: dict, h: int, seed: int | None = None) -> Path:
    """results/base/<model>_<inputs>_h<h>.csv (seed-averaged) or .../seeds/..._s<seed>.csv."""
    stem = f"{member_name(m)}_h{h}"
    return out("base", "seeds", f"{stem}_s{seed}.csv") if seed is not None else out("base", f"{stem}.csv")


def label_period(df: pd.DataFrame, fcfg: dict) -> pd.Series:
    """'val', 'blend' or 'test' by target date."""
    va, bl = pd.Timestamp(fcfg["split"]["val_end"]), pd.Timestamp(fcfg["split"]["blend_end"])
    td = pd.to_datetime(df["target_date"])
    return pd.Series(np.select([td <= va, td <= bl], ["val", "blend"], "test"), index=df.index)


def frame(origin, target, base, true, pred_ret, **extra) -> pd.DataFrame:
    """The one layout every member writes: log-return forecast plus its price."""
    base = np.asarray(base, float)
    pred_ret = np.asarray(pred_ret, float)
    df = pd.DataFrame({"origin_date": pd.DatetimeIndex(origin), "target_date": pd.DatetimeIndex(target),
                       "base_price": base, "true_price": np.asarray(true, float),
                       "pred_ret": pred_ret, "pred_price": base * np.exp(pred_ret)})
    for k, v in extra.items():
        df[k] = np.asarray(v)
    return df
