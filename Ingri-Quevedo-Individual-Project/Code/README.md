# Ingri Quevedo: individual code

These are copies of the scripts I wrote or contributed to for the Group 4 final project. The originals live in the
group repository, and the scripts read their data and config files through paths relative to the original
locations. **Run them from the original folders** (listed below), not from this copy.

## 1. Satellite supply pipeline (main individual work)

Copied from `Code/input_models/satellite/`. It turns Sentinel-2 images of the Strait of Hormuz into daily oil-supply
features for the forecasting network. Every script reads `config_satellite.yaml`. Run the scripts in this order:

| Order | Script | What it does |
|---|---|---|
| 1 | `s01_search_scenes.py` | Searches the Element 84 STAC API for Sentinel-2 L2A scenes of the strait, 2023–2026 |
| 2 | `s02_download_scenes.py` | Downloads the AOI window of each date and mosaics the tiles into one 5-band GeoTIFF (RGB, NIR, SCL) on a fixed UTM grid |
| 3 | `s03_prepare_labels.py` | Converts the Ai2 Sentinel-2 vessel dataset into 512 px chips with YOLO boxes (`ai2`), plus `stats` and `preview` |
| 4 | `s03b_hormuz_chips.py` | Exports 300 Hormuz chips with pre-annotations (`export`), then splits them by date into train/val/test (`import`) |
| 5 | `s04_train_detector.py` | Fine-tunes Faster R-CNN (ResNet-50 + FPN): stage 1 COCO → Ai2, stage 2 Ai2 → Hormuz |
| 6 | `s04b_threshold_sweep.py` | Scores the trained detector at several score thresholds and picks the threshold on validation |
| 7 | `s05_detect_scenes.py` | Runs the detector over every scene, checks water and cloud, and measures each hull |
| 8 | `s06_build_supply_series.py` | Size classes → deadweight → barrels per zone and date, with a cloud-coverage correction |
| 9 | `s07_calibrate_and_export.py` | Scales the series to IMF PortWatch AIS, filters spikes, exports the daily features |

The `hormuz/` package is shared by those scripts: `common.py` (config, grid, zones), `raster.py` (reading
Sentinel-2), `detector.py` (model, data loader, augmentation, metrics, sliding-window inference) and `measure.py`
(hull length and deadweight).

Example commands (from `Code/input_models/satellite/`):

```bash
python s01_search_scenes.py
python s02_download_scenes.py --workers 4
python s03_prepare_labels.py ai2 --workers 8
python s04_train_detector.py --sources ai2 --backbone coco --max-train 15000 --pos-frac 0.5 --epochs 6 --tag ai2_coco
python s03b_hormuz_chips.py export --n 300 --ckpt weights/ai2_coco/best.pt
python s03b_hormuz_chips.py import
python s04_train_detector.py --sources hormuz --init weights/ai2_coco/best.pt --epochs 15 --lr 0.003 --tag hormuz_ft
python s04b_threshold_sweep.py --tag hormuz_ft
python s05_detect_scenes.py --ckpt weights/hormuz_ft/best.pt
python s06_build_supply_series.py
python s07_calibrate_and_export.py --portwatch-csv ../../../Data/satellite/portwatch/Daily_Chokepoints_Data.csv --ais-lag 3
```

## 2. Experiments on the forecasting network

| Script | Original location | What it does |
|---|---|---|
| `main_model/stationarity.py` | `Code/main_model/` | ADF tests, ACF and PACF of WTI in levels and in daily log growth |
| `main_model/gpr_experiments.py` | `Code/main_model/` | Geopolitical Risk index as an input, with delays of 1–10 days |
| `main_model/trends_experiments.py` | `Code/main_model/` | Google Trends inputs with several publication delays |
| `main_model/rolling_select.py` | `Code/main_model/` | Ranks the candidate networks on walk-forward years 2019–2025 |
| `data_collection/fetch_google_trends.py` | `Code/data_collection/` | Downloads the Google Trends series |
| `main_model/feedback.py` | `Code/main_model/` | NARX-style prediction feedback: the model's own past out-of-sample errors as inputs, trained in two stages (implemented, not run for the final results) |
| `project.py` | `Code/` | Shared config loading, paths and seeding used by every script in `Code/` (project structure) |

Run them as modules from `Code/`, for example `python -m main_model.rolling_select`.

## 3. Presentation app and live demo

Copied from `Final-Group-Presentation/`. This is the Streamlit website we presented. I built the app and the live
demo; the slide files also hold content about my teammates' parts of the project.

| Script | Original location | What it does |
|---|---|---|
| `presentation_demo/app.py` | `Final-Group-Presentation/` | Entry point: page setup, sidebar and slide navigation |
| `presentation_demo/content.py` | same | Editable text: names, slide titles, headlines and speaker notes |
| `presentation_demo/loaders.py` | same | Data access: every number on every slide is read from here |
| `presentation_demo/theme.py` | same | Colours, fonts, the Plotly template and the slide layout |
| `presentation_demo/requirements-presentation.txt`, `.streamlit/config.toml` | same | Dependencies and Streamlit settings |
| `presentation_demo/slides/01_nowcasting.py` … `08_lessons.py`, `A1_training.py` … `A4_references.py` | `Final-Group-Presentation/slides/` | One file per slide, plus the appendix slides |

**Live demo** (`demo/`, used by slides 4 and 7):

| Script | Original location | What it does |
|---|---|---|
| `presentation_demo/demo/ship_counter.py` | `Final-Group-Presentation/demo/` | Runs the trained ship detector on a Sentinel-2 crop and converts ships to barrels |
| `presentation_demo/demo/detector_math.py` | same | The panel that explains how the detector was trained (equations, curves, metrics) |
| `presentation_demo/demo/time_machine.py` | same | Runs the group's forecasting network for any day of 2026 |
| `presentation_demo/demo/ui.py` | same | Streamlit widgets for both demos |
| `presentation_demo/demo/precompute.py` | same | Stores demo results and timings ahead of time |
| `presentation_demo/demo/export_demo_crops.py` | same | Cuts the sample images out of the downloaded scenes |
| `presentation_demo/demo/smoke_test.py` | same | Headless click-through test of the demo slide |

Run it from `Final-Group-Presentation/` with `streamlit run app.py`.
