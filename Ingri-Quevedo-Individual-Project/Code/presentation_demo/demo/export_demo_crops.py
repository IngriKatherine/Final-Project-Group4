"""Cut the demo images for the ship counter out of the downloaded Sentinel-2 scenes.

Each sample is a square window of one scene (Data/satellite/scenes/S2_YYYYMMDD.tif, written by s02), saved as
    inputs/ship_counter/<id>_rgb.png   red, green, blue: exactly the 8-bit values the detector was trained on
    inputs/ship_counter/<id>_nir.png   near infrared: used to measure the hull length and to mask land
and described in inputs/ship_counter/samples.json, together with what the full pipeline (s05) found in the same
window, so the demo can show that it reproduces the pipeline.

Optional: --labels-dir points at YOLO chips with labels (Data/satellite/labels/hormuz/test); the first
--n-labelled chips are copied as extra samples with their ground truth, so the demo can score itself.

Run from Final-Group-Presentation/ (needs rasterio, which the presentation itself does not need):
    python demo/export_demo_crops.py
    python demo/export_demo_crops.py --labels-dir ../Data/satellite/labels/hormuz/test --n-labelled 3
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parents[1]
OUT = DEMO / "inputs" / "ship_counter"

# Windows chosen from Data/satellite/detections/detections.csv: clear scenes (no cloud, no sun glint) where the
# 28 Feb 2026 closure is most visible. x0, y0 = top-left pixel on the 10 m AOI grid (same grid for every date).
SAMPLES = [
    dict(id="lane_before", place="Shipping lane (Omani traffic-separation scheme)", date="2026-02-16",
         x0=4864, y0=4736, size=1024, when="before the closure"),
    dict(id="lane_after", place="Shipping lane (Omani traffic-separation scheme)", date="2026-04-07",
         x0=4864, y0=4736, size=1024, when="after the closure"),
    dict(id="anchorage_before", place="Larak-Qeshm anchorage", date="2026-02-16",
         x0=3200, y0=0, size=1024, when="before the closure"),
    dict(id="anchorage_after", place="Larak-Qeshm anchorage", date="2026-04-07",
         x0=3200, y0=0, size=1024, when="after the closure"),
]


def pipeline_counts(det: pd.DataFrame | None, s: dict) -> dict:
    """What s05 found in this window on this date (whole-scene run, same detector)."""
    if det is None:
        return {}
    x = det[(det.date == s["date"]) & det.x.between(s["x0"], s["x0"] + s["size"], inclusive="left")
            & det.y.between(s["y0"], s["y0"] + s["size"], inclusive="left")]
    return dict(pipeline_ships=int(len(x)), pipeline_large=int((x.size_class == "large").sum()),
                pipeline_dwt_large=float(x.dwt_est.sum()))


def export_window(scene: Path, s: dict) -> dict:
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(scene) as src:
        a = src.read([1, 2, 3, 4], window=Window(s["x0"], s["y0"], s["size"], s["size"]))
        cx, cy = src.xy(s["y0"] + s["size"] // 2, s["x0"] + s["size"] // 2)
        crs = src.crs
    Image.fromarray(np.ascontiguousarray(a[:3].transpose(1, 2, 0))).save(OUT / f"{s['id']}_rgb.png", optimize=True)
    Image.fromarray(a[3]).save(OUT / f"{s['id']}_nir.png", optimize=True)
    try:                                         # window centre in lon/lat (pyproj is optional)
        from pyproj import Transformer
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(cx, cy)
        s = dict(s, lon=round(float(lon), 3), lat=round(float(lat), 3))
    except ImportError:
        pass
    return dict(s, rgb=f"{s['id']}_rgb.png", nir=f"{s['id']}_nir.png", no_data=float((a[0] == 0).mean()))


def export_labelled(labels_dir: Path, n: int) -> list[dict]:
    """Copy labelled test chips (RGB only: the chips have no near-infrared band).

    The labels are stage 1's boxes (pre-annotations), not hand-checked."""
    imgs = sorted((labels_dir / "images").glob("*.png"))
    # chips with the most ships first: more to look at
    def n_ships(p):
        f = labels_dir / "labels" / (p.stem + ".txt")
        return len([l for l in f.read_text().splitlines() if l.strip()]) if f.exists() else 0
    imgs = sorted(imgs, key=n_ships, reverse=True)[:n]
    out = []
    for k, p in enumerate(imgs, 1):
        sid = f"labelled_{k}"
        shutil.copy(p, OUT / f"{sid}_rgb.png")
        shutil.copy(labels_dir / "labels" / (p.stem + ".txt"), OUT / f"{sid}_labels.txt")
        out.append(dict(id=sid, place=f"Test chip {k}, automatic labels ({p.stem})", date="", when="test set, never trained on",
                        rgb=f"{sid}_rgb.png", nir=None, labels=f"{sid}_labels.txt", size=Image.open(p).size[0]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes-dir", default=str(ROOT / "Data" / "satellite" / "scenes"))
    ap.add_argument("--detections", default=str(ROOT / "Data" / "satellite" / "detections" / "detections.csv"))
    ap.add_argument("--labels-dir", default=None, help="YOLO chips with labels (stage-1 pre-annotations), e.g. .../labels/hormuz/test")
    ap.add_argument("--n-labelled", type=int, default=3)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    det = pd.read_csv(args.detections) if Path(args.detections).exists() else None
    samples = []
    for s in SAMPLES:
        scene = Path(args.scenes_dir) / f"S2_{s['date'].replace('-', '')}.tif"
        if not scene.exists():
            print(f"skip {s['id']}: {scene} not found")
            continue
        samples.append(export_window(scene, s) | pipeline_counts(det, s))
        print(f"{s['id']}: {samples[-1].get('pipeline_ships')} ships / {samples[-1].get('pipeline_large')} large in s05")
    if args.labels_dir:
        samples += export_labelled(Path(args.labels_dir), args.n_labelled)
    old = OUT / "samples.json"
    if old.exists():                               # keep samples exported earlier from other scenes
        keep = [s for s in json.loads(old.read_text()) if s["id"] not in {x["id"] for x in samples}]
        samples = keep + samples
    old.write_text(json.dumps(samples, indent=2))
    print(f"{len(samples)} samples -> {old}")


if __name__ == "__main__":
    main()
