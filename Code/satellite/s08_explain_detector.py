"""s08 - Show HOW the detector finds ships: the assets for the presentation's "How the CNN sees a ship" slide.

For every Hormuz chip (data/hormuz_to_label/images, 512 x 512 px at 10 m = 5.1 x 5.1 km) the trained
Faster R-CNN is run step by step and each intermediate result is saved:

    1. input        the RGB chip, upsampled 512 -> 800 px inside the model
    2. objectness   where the network thinks a ship might be: the region proposal network's
                    objectness score (sigmoid, best anchor) at every position, max over the FPN
                    levels, as a heatmap PNG. Unlike raw feature strength it ignores land, cloud
                    and tile seams.
    3. proposals    the region proposal network's top candidate boxes ("something might be here")
    4. detections   the box head's final boxes and scores, kept down to a score of 0.05 so the
                    presentation can move the score cutoff live

Writes figures/explain/heat_<chip>.png and figures/explain/explain.json. Runs on CPU (~3-6 s per chip).

    python s08_explain_detector.py                         # all chips, runs/hormuz_ft/best.pt
    python s08_explain_detector.py --ckpt runs/ai2_coco/best.pt --n 40
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from hormuz.common import P, get_logger, load_cfg
from hormuz.detector import build_model

log = get_logger("s08")


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="runs/hormuz_ft/best.pt")
    ap.add_argument("--n", type=int, default=None, help="only the first n chips (manifest order)")
    ap.add_argument("--top-proposals", type=int, default=150)
    ap.add_argument("--min-score", type=float, default=0.05)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from matplotlib import colormaps
    from PIL import Image

    torch.set_grad_enabled(False)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    # Same architecture as the trained detector; "scratch" only avoids downloading COCO weights
    # that the checkpoint overwrites anyway.
    arch = "scratch" if ck["backbone"] in ("coco", "imagenet") else ck["backbone"]
    model = build_model(cfg, arch, ck.get("stats"))
    model.load_state_dict(ck["model"])
    model.eval()

    src = P(cfg, "hormuz_export")
    out = P(cfg, "figures_dir") / "explain"
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(src / "manifest.csv")
    if args.n:
        man = man.head(args.n)
    cmap = colormaps["magma"]

    result = {"ckpt": args.ckpt, "chip_px": None, "metres_per_px": cfg["aoi"]["resolution"], "chips": {}}
    t0 = time.time()
    for k, r in enumerate(man.itertuples()):
        img = np.asarray(Image.open(src / "images" / f"{r.chip}.png").convert("RGB"))
        h, w = img.shape[:2]
        result["chip_px"] = w
        x = torch.from_numpy(img.transpose(2, 0, 1).copy()).float().div(255)

        images, _ = model.transform([x])                      # normalise + resize 512 -> 800
        feats = model.backbone(images.tensors)                # FPN levels '0' (stride 4) ... 'pool'
        proposals, _ = model.rpn(images, feats)               # sorted by objectness
        dets, _ = model.roi_heads(feats, proposals, images.image_sizes)
        dets = model.transform.postprocess(dets, images.image_sizes, [(h, w)])[0]

        sy, sx = h / images.image_sizes[0][0], w / images.image_sizes[0][1]
        prop = proposals[0][: args.top_proposals].numpy() * np.array([sx, sy, sx, sy])
        keep = dets["scores"] >= args.min_score
        boxes, scores = dets["boxes"][keep].numpy(), dets["scores"][keep].numpy()

        objectness, _ = model.rpn.head(list(feats.values()))   # per level: (1, anchors, H, W) logits
        size = objectness[0].shape[-2:]
        heat = torch.stack([F.interpolate(o.sigmoid().amax(1, keepdim=True), size=size, mode="bilinear")
                            for o in objectness]).amax(0)[0, 0].numpy()
        rgb = (cmap(np.clip(heat, 0, 1))[..., :3] * 255).astype(np.uint8)
        Image.fromarray(rgb).resize((w, h), Image.BILINEAR).save(out / f"heat_{r.chip}.png")

        result["chips"][r.chip] = {
            "date": r.date, "period": r.period,
            "boxes": np.round(boxes, 1).tolist(), "scores": np.round(scores, 4).tolist(),
            "proposals": np.round(prop, 1).tolist(),
        }
        if k % 20 == 0:
            log.info("[%d/%d] %s: %d detections >= 0.5, %.1f s/chip", k + 1, len(man), r.chip,
                     int((scores >= 0.5).sum()), (time.time() - t0) / (k + 1))

    (out / "explain.json").write_text(json.dumps(result))
    log.info("wrote %d chips -> %s", len(result["chips"]), out)


if __name__ == "__main__":
    main()
