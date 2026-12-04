"""Config loading, paths and seeding shared by every script in Code/."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent                      # repo root: holds Code/ and Data/


def load_config(file: str | Path = CODE_DIR / "config.yaml") -> dict:
    with open(file) as f:
        return yaml.safe_load(f)


def path(cfg: dict, key: str, *parts: str, mkdir: bool = True) -> Path:
    """Absolute path of cfg['paths'][key] (relative to the repo root), joined with parts."""
    p = ROOT / cfg["paths"][key]
    folder = p if p.suffix == "" else p.parent
    if mkdir:
        folder.mkdir(parents=True, exist_ok=True)
    return p.joinpath(*parts) if parts else p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj, file: str | Path) -> None:
    Path(file).parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w") as f:
        json.dump(obj, f, indent=2, default=str)
