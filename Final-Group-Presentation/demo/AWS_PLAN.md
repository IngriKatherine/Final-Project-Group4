# Plan for Claude Code on the AWS machine (g5.xlarge, 3.92.82.34): finish the live demo

**Deadline: presentation on Wed 9 Dec 2026, 6 pm. Target: everything below done by Wed noon.**

You are working in `/home/ubuntu/Final-Project-Group4` (Group 4, deep learning final project) on the AWS g5.xlarge
(1 × A10G GPU, 4 vCPUs, 16 GB RAM). The presentation is a Streamlit app in `Final-Group-Presentation/`. A new slide,
"Live demo" (`slides/11_demo.py`), runs two models the group trained:

* the **ship detector** (Faster R-CNN, `Code/input_models/satellite/weights/hormuz_ft/best.pt`) on Sentinel-2 crops,
* the **forecasting network** (`Code/results/main_model.pt`) on any day of 2026.

The demo code, inputs and docs are in `Final-Group-Presentation/demo/` (read `demo/README.md` first). The code was
written and tested against the laptop's data, **but the laptop's detector weights are truncated** (both `.pt` files
under `Code/input_models/satellite/weights/` are about 10 MB short of the end, so the last six tensors are missing and PyTorch
cannot open them). So the demo has never run
with the real detector weights. Your job is to run it here with the intact weights, produce the stored results the
slide shows, add hand-labelled test chips, and report back.

## Rules

* **No git at all.** Do not run `git commit`, `git push`, `git pull`, `git checkout`, `git stash`, `git reset`, `git add`
  or anything else that changes the repository's history, branches or index (`git status` / `git log` to *look* are fine).
  The user works on the branch `Ingri_finalwork` on the laptop and commits there herself.
* **Files move only through the PyCharm deployment mapping** (laptop project folder ↔ `/home/ubuntu/Final-Project-Group4`,
  server "AWS"). The user uploads the demo files from the laptop before you start and downloads your outputs afterwards.
  Write every output inside `/home/ubuntu/Final-Project-Group4/Final-Group-Presentation/demo/` (temporary files in
  `/tmp`), and list each file you created or changed in the report, so the user knows exactly what to download.
* Only run what this plan says, on this machine. Do not start other long jobs, servers that stay running, or
  installs outside the Python environment of step 2.
* Do **not** retrain anything unless step 3 says so. Do **not** change anything under `Code/` (the pipeline and
  the main model) or the other slides. Only `Final-Group-Presentation/demo/` and, if a bug forces it,
  `slides/11_demo.py`.
* Do not delete or move any existing file (the deployment mapping would then miss or overwrite it on the laptop).
* Ask before any step that would take more than 15 minutes of GPU time.
* Keep a log of what you ran and what it printed; the report at the end is built from it.

## Steps

### 1. Check that the demo files have been uploaded

```bash
cd /home/ubuntu/Final-Project-Group4
ls Final-Group-Presentation/demo Final-Group-Presentation/demo/inputs/ship_counter Final-Group-Presentation/slides/11_demo.py
```

`demo/` must contain `ship_counter.py`, `time_machine.py`, `detector_math.py`, `precompute.py`,
`export_demo_crops.py`, `smoke_test.py`, `inputs/ship_counter/samples.json` and 8 PNGs. If they are not there,
the user has not uploaded them yet (PyCharm: right-click `Final-Group-Presentation` → Deployment → Upload to AWS):
stop and ask for them.

### 2. Python environment

Use the Python that ran the satellite pipeline (it has torch with CUDA and rasterio). Check and install what is missing:

```bash
python -c "import torch, torchvision, rasterio; print(torch.__version__, torch.cuda.is_available(), torchvision.__version__)"
pip install -r Final-Group-Presentation/requirements-presentation.txt   # streamlit 1.60, plotly, starlette<1.5, pillow, scipy, openpyxl
python -c "import streamlit, pyproj; print(streamlit.__version__)" || pip install pyproj
```

Do not upgrade torch if it already works with CUDA (skip the `torch` lines of the requirements file in that case).

### 3. Check the detector weights (most important)

```bash
cd /home/ubuntu/Final-Project-Group4/Code/input_models/satellite
ls -l weights/*/best.pt && sha256sum weights/hormuz_ft/best.pt
python -c "
import torch, json
ck = torch.load('weights/hormuz_ft/best.pt', map_location='cpu', weights_only=False)
m = json.load(open('weights/hormuz_ft/metrics.json'))
print('epoch', ck['epoch'], 'backbone', ck['backbone'], 'tensors', len(ck['model']))
print('val AP in checkpoint', ck['val']['ap'], '| metrics.json', m['val']['ap'])"
```

Expected: loads without error, epoch 15, backbone `coco`, 404 tensors, val AP 0.9239 in both, file about 173 MB (the laptop's truncated copy is 163,143,680 bytes).

* **If it loads:** go on. Write down the size and SHA-256 for the report (the user copies this file to the laptop).
* **If it does not load here either:** check `weights/ai2_coco/best.pt` the same way. If stage 1 is intact and the Hormuz
  chips exist (`Data/satellite/labels/hormuz/{train,val,test}`), re-run stage 2 only (about 4 minutes on the A10G):
  ```bash
  python s04_train_detector.py --sources hormuz --init weights/ai2_coco/best.pt --epochs 15 --lr 0.003 --tag hormuz_ft
  ```
  It rewrites `weights/hormuz_ft/{best.pt,metrics.json,history.csv}`; report the new test AP next to the old one (0.882).
  If stage 1 is damaged too, stop and ask (stage 1 takes about 1.6 h).

### 4. Were the demo dates used for fine-tuning?

The demo shows crops from the scenes of **2026-02-16** and **2026-04-07**. The Hormuz chips were split by date
(s03b). Find out which split (if any) holds chips from those two dates:

```bash
cd /home/ubuntu/Final-Project-Group4
ls Data/satellite/labels/hormuz/*/images | grep -E "2026-?02-?16|2026-?04-?07" | head
ls Data/satellite/hormuz_to_label 2>/dev/null | head      # export index of s03b, if present
```

Report the result. Chips in `train`/`val` from those dates mean the demo shows partly *seen* images: then add the
words "(date used in fine-tuning)" to the `when` field of the affected samples in
`Final-Group-Presentation/demo/inputs/ship_counter/samples.json`. Do not pick new dates unless the user asks.

### 5. Add hand-labelled test chips (the slide can then score itself against labels)

```bash
cd /home/ubuntu/Final-Project-Group4/Final-Group-Presentation
python demo/export_demo_crops.py --labels-dir ../Data/satellite/labels/hormuz/test --n-labelled 3
python -c "import json; s=json.load(open('demo/inputs/ship_counter/samples.json')); print(len(s), [x['id'] for x in s])"
```

Expected: 7 samples (`lane_before`, `lane_after`, `anchorage_before`, `anchorage_after`, `labelled_1..3`) and new files
`labelled_k_rgb.png` and `labelled_k_labels.txt`. If the scenes are present here the 4 crops are re-exported: the
`pipeline_ships` / `pipeline_large` numbers must stay 35/7, 10/0, 46/26, 18/10 (otherwise `detections.csv` here differs from
the laptop's: report it). If `Data/satellite/labels/hormuz/test` does not exist, skip this step and report.

### 6. Stored results and checks

CPU first (that is what the laptop does; gives the timing), then GPU to compare:

```bash
cd /home/ubuntu/Final-Project-Group4/Final-Group-Presentation
CUDA_VISIBLE_DEVICES= python demo/precompute.py --device cpu 2>&1 | tee /tmp/precompute_cpu.log
python demo/precompute.py --device cuda --skip-forecast 2>&1 | tee /tmp/precompute_gpu.log
```

The last run writes `demo/inputs/ship_counter/precomputed/*.json` (the GPU run overwrites the CPU files; both are fine).
Expected:

* Tanker-size counts at threshold 0.5 close to the pipeline: lane 7 → 0, anchorage 26 → 10 (the crop has edges and no
  cloud mask, so ±2-3 is normal). The script prints `WARNING` when a count is far off.
* Labelled chips: most labelled ships found (the test recall was 0.94), a few false alarms (precision 0.64).
* Time machine: `max |live - saved test forecast| = 0.0000` for h = 1, 5, 20 and `ALL CHECKS PASSED`.
  If `Data/charts/wti_charts.npz`, `Data/GPR/data_gpr_daily_recent.xlsx` or `Code/results/main_model.pt` are missing on
  this machine, the forecast part fails: run with `--skip-forecast` and report it (it was verified on the laptop's data).

### 7. Look at the pictures

```bash
python - <<'EOF'
import sys; sys.path.insert(0, ".")
from demo import ship_counter as sc
for s in sc.load_samples():
    rgb, nir = sc.read_sample(s); ships, meta = sc.load_precomputed(s["id"])
    gt = sc.read_labels(s, rgb.shape[1], rgb.shape[0])
    for thr in (0.5, 0.7):
        k = sc.keep(ships, thr); print(s["id"], thr, sc.summarize(k))
    sc.draw(rgb, sc.keep(ships, 0.5), gt=gt).save(f"/tmp/demo_{s['id']}.png")
EOF
```

Open every `/tmp/demo_*.png` (read the image files) and judge: are the boxes on ships, or on waves, wakes, land or
cloud? Are the red (tanker-size) boxes on the long ships? Report per sample, and say whether 0.5 or a higher default
threshold gives a cleaner picture. Do not change the default in the code; just recommend.

### 8. Headless test of the slide

```bash
python demo/smoke_test.py --live
```

Must end with `SMOKE TEST PASSED` and show "stored result: yes" for every sample. Fix only real bugs in `demo/` or
`slides/11_demo.py`, keep the fix minimal, and rerun.

### 9. Nothing to commit

Do not commit or push. Make the file list for the report:

```bash
cd /home/ubuntu/Final-Project-Group4
find Final-Group-Presentation/demo Final-Group-Presentation/slides/11_demo.py -type f -newer Final-Group-Presentation/demo/AWS_PLAN.md \
     -not -path "*__pycache__*" | sort
```

### 10. Report back (to paste into the chat with the user)

1. Weights: loads? size, SHA-256, epoch, val AP; retrained or not.
2. Fine-tuning dates check (step 4).
3. The table from step 6 (CPU seconds per sample, ships, tanker-size, Mbbl, s05 numbers, labelled hits/false alarms/misses)
   and the time-machine check.
4. Your judgement of the pictures and the recommended threshold (step 7).
5. Smoke test result and any code fixes (file + one line each).
6. The files to download through the deployment mapping, as two lists: (a) everything from step 9, (b) the detector
   weights `Code/input_models/satellite/weights/hormuz_ft/best.pt` (plus `metrics.json` and `history.csv` if step 3
   retrained it), with the SHA-256 the user should see after downloading (PowerShell: `Get-FileHash <file>`).

## After this (on the presentation laptop, done by the user)

1. `git checkout Ingri_finalwork` (before uploading, so the AWS copy matches this branch).
2. PyCharm: right-click `Final-Group-Presentation` → Deployment → **Upload to AWS**; then give Claude Code this plan.
3. When the report is back: right-click each folder / file of the report's list (`Final-Group-Presentation/demo`,
   `Code/input_models/satellite/weights/hormuz_ft/best.pt`) → Deployment → **Download from AWS**. Download only those
   paths, not the whole project, so nothing else on the laptop is overwritten.
4. Check the weights: `Get-FileHash Code\input_models\satellite\weights\hormuz_ft\best.pt` = the SHA-256 in the report.
5. Test, then commit on `Ingri_finalwork` yourself (`.pt` files stay out: they are in `.gitignore`):

```powershell
cd C:\Users\k_the\main\01_deeplearning_ai\Final-Project-Group4\Final-Group-Presentation
..\.venv\Scripts\python demo\smoke_test.py --live
..\.venv\Scripts\streamlit run app.py
git add . ; git commit -m "Live demo: ship counter and forecast time machine"
```
