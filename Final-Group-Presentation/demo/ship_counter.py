"""Ship counter demo: the ship detector WE trained (s04: Faster R-CNN, COCO -> Ai2 vessels -> Hormuz chips)
run on one Sentinel-2 image, and the ships it finds turned into tanker capacity the same way s05/s06 do it.

Steps for one image (all reused from Code/input_models/satellite/hormuz/, so the demo is the pipeline):
    1. sliding 512-px tiles (stride 448), each upsampled to 800 px inside the network   detector.predict_scene
    2. Faster R-CNN forward pass -> boxes + ship scores; NMS across tiles
    3. drop detections on land (needs the near-infrared band: water index NDWI)          same rule as s05
    4. hull length from the brightest blob under each box                                measure.hull_size
    5. size class (< 60 m small, 60-150 m medium, >= 150 m tanker-size) and deadweight
       DWT = 300,000 t x (L / 330 m)^3.3, barrels = 7.33 x tonnes                         measure.dwt_from_length

Everything here runs on a laptop CPU. The architecture is built WITHOUT downloading COCO weights: all
weights come from our checkpoint (Code/input_models/satellite/weights/hormuz_ft/best.pt).
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parents[1]
SAT_CODE = ROOT / "Code" / "input_models" / "satellite"
INPUTS = DEMO / "inputs" / "ship_counter"
PRECOMPUTED = INPUTS / "precomputed"
DEFAULT_CKPT = Path(os.environ.get("DEMO_DETECTOR_CKPT", SAT_CODE / "weights" / "hormuz_ft" / "best.pt"))
if str(SAT_CODE) not in sys.path:
    sys.path.insert(0, str(SAT_CODE))

from hormuz.common import load_cfg  # noqa: E402  (only numpy / yaml at import time)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SIZE_COLORS = {"large": "#e8402f", "medium": "#f29a1b", "small": "#36c5f0", "unknown": "#8f9aa3"}
SIZE_LABELS = {"large": "tanker-size (>= 150 m)", "medium": "medium (60-150 m)", "small": "small (< 60 m)",
               "unknown": "size not measured"}
DISPLAY_GAIN = 2.5          # the chips store reflectance 0-0.25 as 0-255, so they look dark: brighten for display only
MAX_SIDE = 2048             # larger uploads are cut to their centre (CPU time grows with the number of tiles)


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
def build_offline(cfg: dict):
    """Same network as hormuz.detector.build_model(backbone='coco'), but with random initial weights, so
    nothing is downloaded: the trained weights are loaded from our checkpoint right after."""
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    d = cfg["detector"]
    model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=91,
                                       image_mean=IMAGENET_MEAN, image_std=IMAGENET_STD,
                                       min_size=d["min_size"], max_size=d["max_size"], box_detections_per_img=300,
                                       rpn_pre_nms_top_n_test=2000, rpn_post_nms_top_n_test=1000,
                                       box_score_thresh=0.05)
    sizes = tuple((int(s),) for s in d["anchor_sizes"])
    model.rpn.anchor_generator = AnchorGenerator(sizes=sizes, aspect_ratios=((0.5, 1.0, 2.0),) * len(sizes))
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)        # background + vessel
    return model


def load_detector(ckpt_file: str | Path = DEFAULT_CKPT, device: str = "cpu"):
    """-> (model in eval mode, info dict). Raises FileNotFoundError if the checkpoint is missing."""
    import torch

    ckpt_file = Path(ckpt_file)
    if not ckpt_file.exists():
        raise FileNotFoundError(ckpt_file)
    cfg = load_cfg()
    ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    if ck.get("backbone", "coco") not in ("coco", "imagenet", "scratch"):
        raise ValueError(f"checkpoint backbone {ck['backbone']!r}: use hormuz.detector.build_model instead")
    model = build_offline(cfg)
    model.load_state_dict(ck["model"])                  # strict: every tensor must match
    model.to(device).eval()
    info = dict(file=str(ckpt_file), epoch=ck.get("epoch"), backbone=ck.get("backbone"), sources=ck.get("sources"),
                val=ck.get("val", {}), n_params=int(sum(p.numel() for p in model.parameters())), device=device)
    return model, info


# -----------------------------------------------------------------------------
# Inputs
# -----------------------------------------------------------------------------
def load_samples() -> list[dict]:
    f = INPUTS / "samples.json"
    return json.loads(f.read_text()) if f.exists() else []


def read_sample(s: dict) -> tuple[np.ndarray, np.ndarray | None]:
    rgb = np.asarray(Image.open(INPUTS / s["rgb"]).convert("RGB"))
    nir = np.asarray(Image.open(INPUTS / s["nir"]).convert("L")) if s.get("nir") else None
    return rgb, nir


def read_labels(s: dict, w: int, h: int) -> np.ndarray | None:
    """Hand labels of a labelled chip as (N, 4) xyxy pixel boxes, or None."""
    if not s.get("labels"):
        return None
    from hormuz.detector import read_yolo
    return read_yolo(INPUTS / s["labels"], w, h)


def read_upload(data: bytes, nir_data: bytes | None = None) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Uploaded image (PNG / JPG / TIFF) -> rgb uint8, optional nir uint8, note for the user."""
    img = Image.open(io.BytesIO(data))
    note = ""
    rgb = np.asarray(img.convert("RGB"))
    nir = np.asarray(Image.open(io.BytesIO(nir_data)).convert("L")) if nir_data else None
    if nir is not None and nir.shape != rgb.shape[:2]:
        nir, note = None, "The near-infrared image has a different size and was ignored. "
    h, w = rgb.shape[:2]
    if max(h, w) > MAX_SIDE:
        y0, x0 = max((h - MAX_SIDE) // 2, 0), max((w - MAX_SIDE) // 2, 0)
        rgb = rgb[y0:y0 + MAX_SIDE, x0:x0 + MAX_SIDE]
        nir = nir[y0:y0 + MAX_SIDE, x0:x0 + MAX_SIDE] if nir is not None else None
        note += f"The image was larger than {MAX_SIDE} px, so its centre was used. "
    return rgb, nir, note


# -----------------------------------------------------------------------------
# Detection -> ships -> tanker capacity
# -----------------------------------------------------------------------------
def n_tiles(h: int, w: int, tile: int = 512, stride: int = 448) -> int:
    ny = len(range(0, max(h - tile, 0) + 1, stride)) + (1 if h > tile and (h - tile) % stride else 0)
    nx = len(range(0, max(w - tile, 0) + 1, stride)) + (1 if w > tile and (w - tile) % stride else 0)
    return ny * nx


def detect(model, rgb: np.ndarray, nir: np.ndarray | None = None, device: str = "cpu",
           floor: float = 0.3) -> tuple[pd.DataFrame, float]:
    """All detections with score >= floor (the slider then filters without re-running the network).
    -> (ships table, seconds spent in the network)."""
    import torch
    from hormuz.detector import predict_scene

    cfg = load_cfg()
    inf = cfg["inference"]
    torch.set_grad_enabled(False)
    t0 = time.time()
    boxes, scores = predict_scene(model, rgb, torch.device(device), tile=inf["tile"], stride=inf["stride"],
                                  min_score=floor, nms_iou=inf["nms_iou"], batch=4)
    seconds = time.time() - t0
    return measure_ships(boxes, scores, rgb, nir, cfg), seconds


def measure_ships(boxes, scores, rgb: np.ndarray, nir: np.ndarray | None, cfg: dict | None = None) -> pd.DataFrame:
    from hormuz.measure import dwt_from_length, hull_size, size_class

    cfg = cfg or load_cfg()
    meas = cfg["measure"]
    band = nir if nir is not None else rgb.mean(axis=2)          # no NIR: brightness of the true-colour image
    water = None
    if nir is not None:                                          # NDWI > 0: water (same rule as s05)
        g, n = rgb[..., 1].astype(np.float32), nir.astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            water = (g - n) / (g + n) > cfg["inference"]["ndwi_min"]
    rows = []
    for (x0, y0, x1, y1), sc in zip(np.asarray(boxes).reshape(-1, 4), np.asarray(scores)):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        on_water = True
        if water is not None:
            on_water = _ring_fraction(water, cx, cy) >= 0.4
        m = hull_size(band, cx, cy, meas["crop"], meas["k_mad"], cfg["aoi"]["resolution"])
        L = m["length_m"]
        cls = size_class(L, cfg)
        rows.append(dict(x=round(float(cx), 1), y=round(float(cy), 1), x0=float(x0), y0=float(y0), x1=float(x1),
                         y1=float(y1), score=round(float(sc), 3),
                         length_m=round(L, 0) if np.isfinite(L) else np.nan,
                         heading_deg=round(m["heading_deg"], 0) if np.isfinite(m["heading_deg"]) else np.nan,
                         size_class=cls, on_water=on_water,
                         dwt_t=round(float(dwt_from_length(L, cfg)), -2) if cls == "large" else 0.0))
    cols = ["x", "y", "x0", "y0", "x1", "y1", "score", "length_m", "heading_deg", "size_class", "on_water", "dwt_t"]
    return pd.DataFrame(rows, columns=cols)


def _ring_fraction(mask: np.ndarray, cx: float, cy: float, r_out: int = 12, r_in: int = 4) -> float:
    """Share of True pixels in a square ring around (cx, cy) (as in s05_detect_scenes.ring_fraction)."""
    h, w = mask.shape
    x, y = int(round(cx)), int(round(cy))
    y0, y1, x0, x1 = max(y - r_out, 0), min(y + r_out + 1, h), max(x - r_out, 0), min(x + r_out + 1, w)
    win = mask[y0:y1, x0:x1].copy()
    iy, ix = y - y0, x - x0
    win[max(iy - r_in, 0):iy + r_in + 1, max(ix - r_in, 0):ix + r_in + 1] = False
    n = (y1 - y0) * (x1 - x0) - min(2 * r_in + 1, y1 - y0) * min(2 * r_in + 1, x1 - x0)
    return float(win.sum()) / max(n, 1)


def keep(ships: pd.DataFrame, min_score: float) -> pd.DataFrame:
    """Ships above the score threshold and on water."""
    return ships[(ships.score >= min_score) & ships.on_water].reset_index(drop=True)


def summarize(ships: pd.DataFrame) -> dict:
    cfg = load_cfg()
    bpt = cfg["supply"]["barrels_per_tonne"]
    n = ships.size_class.value_counts()
    dwt = float(ships.dwt_t.sum())
    return dict(n_ships=int(len(ships)), n_large=int(n.get("large", 0)), n_medium=int(n.get("medium", 0)),
                n_small=int(n.get("small", 0)), n_unknown=int(n.get("unknown", 0)), dwt_large_t=dwt,
                mbbl_large=dwt * bpt / 1e6)


def score_against_labels(ships: pd.DataFrame, gt: np.ndarray, max_dist: float | None = None) -> dict:
    """Hits / false alarms / misses against hand labels, matched by centre distance (as in s04's evaluation)."""
    from hormuz.detector import match

    max_dist = max_dist or load_cfg()["detector"]["match_distance_px"]
    boxes = ships[["x0", "y0", "x1", "y1"]].to_numpy()
    tp, _ = match(boxes, ships.score.to_numpy(), gt, max_dist)
    hits = int(tp.sum())
    return dict(hits=hits, false_alarms=int(len(tp) - hits), misses=int(len(gt) - hits), n_labels=int(len(gt)))


# -----------------------------------------------------------------------------
# Picture
# -----------------------------------------------------------------------------
def draw(rgb: np.ndarray, ships: pd.DataFrame, gain: float = DISPLAY_GAIN, gt: np.ndarray | None = None,
         pad: int = 4) -> Image.Image:
    """Brightened image with one box per ship, coloured by size class; hand labels (if any) as white circles."""
    img = Image.fromarray(np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    lw = max(2, round(max(img.size) / 400))
    if gt is not None:
        for x0, y0, x1, y1 in gt:
            cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + 3 * pad
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline="#ffffff", width=lw)
    for s in ships.itertuples():
        d.rectangle([s.x0 - pad, s.y0 - pad, s.x1 + pad, s.y1 + pad], outline=SIZE_COLORS[s.size_class], width=lw)
    return img


def display_image(rgb: np.ndarray, gain: float = DISPLAY_GAIN) -> Image.Image:
    return Image.fromarray(np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8))


# -----------------------------------------------------------------------------
# Precomputed results (fallback if torch or the weights are missing on the presentation laptop)
# -----------------------------------------------------------------------------
def save_precomputed(sample_id: str, ships: pd.DataFrame, seconds: float, device: str) -> Path:
    PRECOMPUTED.mkdir(parents=True, exist_ok=True)
    f = PRECOMPUTED / f"{sample_id}.json"
    f.write_text(json.dumps(dict(seconds=round(seconds, 2), device=device,
                                 ships=ships.astype(object).where(ships.notna(), None).to_dict("records")), indent=1))
    return f


def load_precomputed(sample_id: str) -> tuple[pd.DataFrame, dict] | None:
    f = PRECOMPUTED / f"{sample_id}.json"
    if not f.exists():
        return None
    js = json.loads(f.read_text())
    ships = pd.DataFrame(js["ships"], columns=["x", "y", "x0", "y0", "x1", "y1", "score", "length_m", "heading_deg",
                                               "size_class", "on_water", "dwt_t"])
    ships[["length_m", "heading_deg"]] = ships[["length_m", "heading_deg"]].astype(float)
    return ships, dict(seconds=js["seconds"], device=js["device"])
