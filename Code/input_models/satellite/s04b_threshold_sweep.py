"""s04b - Choose the detector's score threshold on the validation chips.

Runs the trained detector once over the validation chips (and the test chips, if any) and
scores the detections at several thresholds. AP does not depend on the threshold; precision,
recall, F1 and the per-chip count error do. The threshold is chosen on VALIDATION only
(best F1); the test numbers at that threshold are reported next to it, never used to choose.

    python s04b_threshold_sweep.py --tag ai2_coco --max-val 2000
    python s04b_threshold_sweep.py --tag hormuz_ft

-> weights/<tag>/threshold_sweep.json
"""
from __future__ import annotations

import argparse

import numpy as np

from hormuz.common import P, get_logger, load_cfg, save_json
from hormuz.detector import ChipDataset, build_model, collate, detection_metrics, list_chips

log = get_logger("s04b")
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)


def predict(model, pairs, device, batch_size):
    import torch
    from torch.utils.data import DataLoader

    dl = DataLoader(ChipDataset(pairs, train=False), batch_size=batch_size, num_workers=4, collate_fn=collate)
    out = []
    model.eval()
    with torch.no_grad():
        for images, targets in dl:
            for o, t in zip(model([im.to(device) for im in images]), targets):
                out.append(dict(boxes=o["boxes"].cpu().numpy(), scores=o["scores"].cpu().numpy(),
                                gt=t["boxes"].numpy()))
    return out


@np.errstate(all="ignore")
def main():
    cfg = load_cfg()
    d = cfg["detector"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-val", type=int, default=None, help="same random subset as s04 (seed 0) if set")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = P(cfg, "runs_dir") / args.tag
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model = build_model(cfg, ck["backbone"], ck.get("stats"))
    model.load_state_dict(ck["model"])
    model.to(device)

    labels_dir = P(cfg, "labels_dir")
    sources = ck["sources"]
    val = list_chips(labels_dir, sources, "val")
    if args.max_val and len(val) > args.max_val:
        # reproduce s04's subset: it draws the train sample first, then the val sample, from one RNG
        rng = np.random.default_rng(ck["args"]["seed"])
        train_n = len(list_chips(labels_dir, sources, "train"))
        mt = ck["args"].get("max_train")
        if mt and train_n > mt:
            rng.choice(train_n, mt, replace=False)
        val = [val[i] for i in rng.choice(len(val), args.max_val, replace=False)]
    test = list_chips(labels_dir, sources, "test")
    log.info("%s: val=%d test=%d chips on %s", args.tag, len(val), len(test), device)

    res = {"val": predict(model, val, device, args.batch_size)}
    if test:
        res["test"] = predict(model, test, device, args.batch_size)
    md = d["match_distance_px"]
    sweep = {split: {str(t): detection_metrics(r, md, t) for t in THRESHOLDS} for split, r in res.items()}
    best_t = max(THRESHOLDS, key=lambda t: sweep["val"][str(t)]["f1"])
    out = {"chosen_on": "val (best F1)", "best_threshold": best_t, "current_default": d["score_threshold"],
           **sweep}
    save_json(out, run_dir / "threshold_sweep.json")
    for split in sweep:
        log.info("%s:", split)
        for t in THRESHOLDS:
            m = sweep[split][str(t)]
            log.info("  thr %.2f  P %.3f  R %.3f  F1 %.3f  count MAE %.3f  bias %+.3f%s", t, m["precision"],
                     m["recall"], m["f1"], m["count_mae"], m["count_bias"], "  <- best on val" if t == best_t else "")
    log.info("best threshold on val: %.2f (default %.2f) -> %s", best_t, d["score_threshold"],
             run_dir / "threshold_sweep.json")


if __name__ == "__main__":
    main()
