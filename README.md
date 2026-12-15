# Computer Vision Portfolio · CSE381/CSE5635

All **18 projects** from the CSE381/CSE5635 Computer Vision capstone catalog (MSA University), each with the
course **baseline** plus **creative variations** of my own, behind one website with a project switcher.

### 🔗 Live site: **[cv237239.vercel.app](https://cv237239.vercel.app/)**

Pick a project in the switcher, upload your own image, and flip between the baseline and the variations to
compare them. Each project README has a **"Variations and how they differ"** section with results.

| # | Project | Tier | Milestone | Variations (beyond the baseline) | Headline result | Live |
|---|---------|------|-----------|----------------------------------|-----------------|------|
| 01 | [Document & ID Scanner](projects/document_scanner) | 1 | M1 | Hough corners · Receipt mode | Corners within 12 px of truth; Hough variant still rectifies with a corner covered | [demo](https://cv237239.vercel.app/p/document-scanner) |
| 02 | [Ring-Road Lane Detector](projects/lane_detector) | 1 | M1 | Curved lanes · Night mode | Curve radius 150 m vs true 146 m; night mode finds both lanes on 5/5 dark frames (baseline 0/5) | [demo](https://cv237239.vercel.app/p/lane-detector) |
| 03 | [Campus Panorama Stitcher](projects/panorama_stitcher) | 1 | M2 | Cylindrical · Multi-band blend | Focal length 603.7 px (true 600); multi-band blend leaves 13× fewer ghost pixels | [demo](https://cv237239.vercel.app/p/panorama-stitcher) |
| 04 | [Egyptian Coin Counter](projects/coin_counter) | 1 | M1 | Watershed · Colour check | Exact total on 10/10 photos; only the colour check survives a 3% scale error | [demo](https://cv237239.vercel.app/p/coin-counter) |
| 05 | [Bubble-Sheet Exam Grader](projects/bubble_sheet_grader) | 1 | M1 | Ambiguity review · Item analysis | 100% per-bubble read accuracy; review mode flags exactly the double/faint marks | [demo](https://cv237239.vercel.app/p/bubble-sheet-grader) |
| 06 | [Court Lines & Top-Down Tactical View](projects/court_view) | 1 | M1 | Colour-segmented lines · Position heat-map | Court corners within 2.4 px; players placed within 0.22 m | [demo](https://cv237239.vercel.app/p/court-view) |
| 07 | [Smart Parking Occupancy](projects/parking_occupancy) | 2 | M4 | MOG2 background · Colour variance | Under hard shadow: edges 9/12, MOG2 10/12, colour variance 12/12 bays | [demo](https://cv237239.vercel.app/p/parking-occupancy) |
| 08 | [Photogrammetric Produce Sizer](projects/produce_sizer) | 2 | M2 | GrabCut · Size + ripeness | 72×64 mm orange within 1.3 mm; GrabCut stays within 1.5 mm on clutter (Otsu off by 15–39 mm) | [demo](https://cv237239.vercel.app/p/produce-sizer) |
| 09 | [Pilgrim ID & Luggage-Tag Rectifier](projects/id_rectifier) | 2 | M2 | Retinex · Gray-world + gamma | Ink F1 0.21 raw → 0.99 with retinex | [demo](https://cv237239.vercel.app/p/id-rectifier) |
| 10 | [Desert HDR Fusion](projects/hdr_fusion) | 2 | M2 | Mertens fusion · Single-shot pseudo-HDR | Clipped pixels 36.9% → 0.3% (Debevec), 12.0% (Mertens) | [demo](https://cv237239.vercel.app/p/hdr-fusion) |
| 11 | [Build-Your-Own ISP](projects/isp_demo) | 2 | M2 | Edge-aware demosaic · Night mode | PSNR 18.1 → 22.5 dB with edge-aware demosaic; night mode noise 9.9 → 1.6 | [demo](https://cv237239.vercel.app/p/isp-demo) |
| 12 | [AR Museum & Campus Guide](projects/ar_guide) | 2 | M2 | Natural marker · Multi-marker | ArUco distance error 0.2%, 0.19 px reprojection; 3/3 markers in multi mode | [demo](https://cv237239.vercel.app/p/ar-guide) |
| 13 | [Crop Leaf-Disease Classifier](projects/leaf_disease_classifier) | 3 | M3 | MobileNetV2 · Lesion severity | MobileNetV2 96.9% vs kNN 55.3% test accuracy on 38 PlantVillage classes | [demo](https://cv237239.vercel.app/p/leaf-disease-classifier) |
| 14 | [Arabic Handwritten Character Classifier](projects/arabic_ocr) | 3 | M3 | CNN · Word reader | CNN 94.5% vs HOG+SVM 83.6% on the AHCD test set | [demo](https://cv237239.vercel.app/p/arabic-ocr) |
| 15 | [Deepfake Face-Frame Detector](projects/deepfake_detector) | 3 | M3 | CNN · Evidence map | CNN 99.8% test accuracy, AUC 1.000 on 140k faces; FFT AUC 0.974 synthetic only | [demo](https://cv237239.vercel.app/p/deepfake-detector) |
| 16 | [Cairo Junction Vehicle Counter](projects/vehicle_counter) | 3 | M3+M4 | CNN classifier · Speed estimate | 5/5 vehicles counted and classified; speed within 5%; CNN 92.9% on MIO-TCD crops | [demo](https://cv237239.vercel.app/p/vehicle-counter) |
| 17 | [Crowd Density Estimator](projects/crowd_density) | 3 | M3+M4 | Head-blob counting · CNN density map | ShanghaiTech B MAE 12.0 (CNN) vs 75.2 (texture); synthetic MAE 1.6 (blobs) | [demo](https://cv237239.vercel.app/p/crowd-density) |
| 18 | [Medical Image Screening Classifier](projects/medical_screening) | 3 | M3 | Class-weighted · Occlusion map | Class-weighted CNN recall 0.98 at precision 0.83 (plain CNN 0.99 / 0.77) | [demo](https://cv237239.vercel.app/p/medical-screening) |

Milestones: M1 Classical toolkit · M2 Camera & image pipeline · M3 Deep vision · M4 Motion & segmentation.

Headline results are measured on synthetic inputs with known ground truth (each project's `samples/make_sample.py`),
so every number is reproducible from a clean clone; each README also has a line for results on my own photos.
Tier 3 CNN rows are measured on each project's public dataset with the trained models in `projects/<folder>/models/`.

## How the variations are compared
📊 **[docs/VARIATIONS.md](docs/VARIATIONS.md)** puts every comparison in one place: an overview of which variation
wins where, the patterns that repeat across projects, and each project's full table and discussion.

Every project exposes the same `run(images, {"variant": ...})` function, so the baseline and its variations
run on the **same inputs** and report the **same metrics**. Each README's variations table lists what changes,
the result on my test set, and a short discussion of where each one wins and fails.

## Training the Tier 3 models
🧠 **[docs/MODELS.md](docs/MODELS.md)** is the training record for every learned model: data, network, training
recipe, results, ONNX format and how to reproduce each one. Raw training output is in [docs/training_logs/](docs/training_logs/).

Projects #13–#18 each have `notebooks/` with a Kaggle notebook and a `train.py`. The models in the repository were
trained locally with `train.py` on an RTX 5070 Ti (about 40 minutes for all six); the Kaggle notebooks run the same
commands on a free GPU. Without an `.onnx` file a CNN variant reports "model not trained yet" and the classical
baseline answers instead.

## Repository layout

```
cvkit/        shared utils: image I/O, the CVResult type, the FastAPI router factory
projects/     one folder per catalog project (core.py · main.py · api.py · tests/ · samples/ · notebooks/)
backend/      FastAPI app that serves every project (runs on my PC behind a Cloudflare tunnel)
web/          Next.js site on Vercel: home grid, project switcher, upload-and-run demo with a variation picker
docs/         PLAN.md (architecture, schedule) and projects.json (project metadata)
```

## How to run

```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m projects.document_scanner.main projects/document_scanner/samples/synthetic_page.jpg --variant hough
pytest
```

Run the website locally against the backend:

```bash
uvicorn backend.main:app --port 8000          # terminal 1, repository root
cd web && cp .env.example .env.local && npm install && npm run dev   # terminal 2
```

The live site reaches the backend on my PC through a Cloudflare tunnel at `https://api.pc-ex.store`
(`.\backend\run_windows.ps1`). Setup steps: [docs/BACKEND.md](docs/BACKEND.md).

## Built with
Python · OpenCV · NumPy · FastAPI · PyTorch (Tier 3 training) · ONNX Runtime · Next.js on Vercel —
CSE381 Computer Vision, MSA University

Licensed under the [MIT License](LICENSE).
