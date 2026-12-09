# Live demos (`demo/ui.py`: ship counter on `slides/04_ships.py`, time machine on `slides/07_results.py`)

Two models **we trained**, run live in the presentation on inputs chosen in the room:

| Tab | Model | Input | Answer |
|---|---|---|---|
| **Ship counter** | Faster R-CNN ship detector (s04: COCO → Ai2 vessels → Hormuz chips), `Code/input_models/satellite/weights/hormuz_ft/best.pt` | a Sentinel-2 image of the strait (4 stored samples, before/after the 28 Feb 2026 closure, or an upload) | ships found, tanker-size ships (≥ 150 m), barrels of tanker capacity in view, boxes on the image |
| **Forecast time machine** | dual-memory network (DTDNN + LSTM), `Code/results/main_model.pt` | any trading day of 2026 | WTI forecasts 1, 5 and 20 days ahead from what was known that day; "Reveal" shows what really happened |

A toggle under the ship counter, **"Show how this model was trained"**, opens six tabs for questions: data and
set-up, feedforward (equations), performance index (the four loss terms), backpropagation and SGD with momentum
(learning-rate schedule, weight decay, clipping, mixed precision), training curves and results, and how boxes
become barrels. Every number there is read from `weights/*/metrics.json` and `history.csv`.

## Run it

```bash
cd Final-Group-Presentation
pip install -r requirements-presentation.txt     # adds torch, torchvision, pillow, scipy, openpyxl
python demo/smoke_test.py --live                  # clicks through the slide headless; must print SMOKE TEST PASSED
streamlit run app.py                              # then open "Live demo" in the sidebar
```

Everything runs on a laptop CPU. The time machine answers in about 10 ms. The detector takes 15-40 s for a
1024 × 1024 sample (9 tiles of 512 px), so the slide first shows the **stored run** of the same model
(`inputs/ship_counter/precomputed/*.json`, made by `demo/precompute.py`) and the button **Run the detector
live** runs it again on the spot. An uploaded image is always run live.

## Files

```
demo/
├── ship_counter.py      detector: load our checkpoint (no download), tiles -> boxes -> hull length -> tonnes, drawing
├── time_machine.py      forecaster: rebuild the inputs of one 2026 day exactly like main_model/test.py, forward pass
├── detector_math.py     the "how it was trained" panel (equations + training curves + results)
├── precompute.py        runs both demos from the command line: stored results, timing, and checks
├── export_demo_crops.py cuts the sample images out of Data/satellite/scenes (needs rasterio)
├── smoke_test.py        headless click-through of the slide (streamlit.testing)
├── AWS_PLAN.md          steps for Claude Code on the AWS machine (weights check, stored results, labelled chips)
└── inputs/ship_counter/
    ├── samples.json                 the samples + what the full pipeline (s05) found in the same window
    ├── <id>_rgb.png, <id>_nir.png   1024 × 1024 crops at 10 m: red-green-blue as the detector sees it, near infrared
    └── precomputed/<id>.json        stored detections (written by precompute.py)
```

Samples: the shipping lane (Omani traffic-separation scheme) and the Larak-Qeshm anchorage on **16 Feb 2026**
(before the closure) and **7 Apr 2026** (after). Both scenes are cloud-free and without sun glint; the s05 run
found 7 → 0 tanker-size ships in the lane window and 26 → 10 at the anchorage.

## If something is wrong

* **"The detector weights could not be loaded"**: the laptop copy of `weights/hormuz_ft/best.pt` is damaged
  (on 8 Dec 2026 both `.pt` files under `weights/` on the presentation laptop were truncated, about 10 MB
  short; the intact `hormuz_ft/best.pt` is about 173 MB). Copy the file again from the AWS machine and compare the SHA-256 printed there
  (PowerShell: `Get-FileHash <file>`). The stored results still show in the meantime.
* **No stored result**: run `python demo/precompute.py` (CPU) or `--device cuda` on AWS.
* **The time machine fails to load**: it needs `Code/results/main_model.pt`, `Data/processed/levels.csv`,
  `Data/charts/wti_charts.npz` and `Data/GPR/data_gpr_daily_recent.xlsx` (the checkpoint was trained with the GPR
  index switched on).
* Another detector checkpoint: `set DEMO_DETECTOR_CKPT=path\to\best.pt` (PowerShell: `$env:DEMO_DETECTOR_CKPT=...`).
