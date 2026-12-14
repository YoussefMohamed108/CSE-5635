# Computer Vision Portfolio · CSE381/CSE5635

All **18 projects** from the CSE381/CSE5635 Computer Vision capstone catalog (MSA University), each with the
course **baseline** plus **creative variations** of my own, behind one website with a project switcher.

### 🔗 Live site: **[cv237239.vercel.app](https://cv237239.vercel.app/)**

Pick a project in the switcher, upload your own image, and flip between the baseline and the variations to
compare them. Each project README has a **"Variations and how they differ"** section with results.

| # | Project | Tier | Course milestone | Variations (beyond the baseline) | Live | Status |
|---|---------|------|------------------|----------------------------------|------|--------|
| 01 | [Document & ID Scanner](projects/document_scanner) | 1 | M1 | Hough corners · Receipt mode | [demo](https://cv237239.vercel.app/p/document-scanner) | ✅ working |
| 02 | [Ring-Road Lane Detector](projects/lane_detector) | 1 | M1 | Curved lanes · Night mode | [demo](https://cv237239.vercel.app/p/lane-detector) | 🛠 in progress |
| 03 | [Campus Panorama Stitcher](projects/panorama_stitcher) | 1 | M2 | Cylindrical · Multi-band blend | [demo](https://cv237239.vercel.app/p/panorama-stitcher) | 🛠 in progress |
| 04 | [Egyptian Coin Counter](projects/coin_counter) | 1 | M1 | Watershed · Colour check | [demo](https://cv237239.vercel.app/p/coin-counter) | 🛠 in progress |
| 05 | [Bubble-Sheet Exam Grader](projects/bubble_sheet_grader) | 1 | M1 | Ambiguity review · Item analysis | [demo](https://cv237239.vercel.app/p/bubble-sheet-grader) | 🛠 in progress |
| 06 | [Court Lines & Top-Down Tactical View](projects/court_view) | 1 | M1 | Colour-segmented lines · Position heat-map | [demo](https://cv237239.vercel.app/p/court-view) | 🛠 in progress |
| 07 | [Smart Parking Occupancy](projects/parking_occupancy) | 2 | M4 | MOG2 background · Colour variance | [demo](https://cv237239.vercel.app/p/parking-occupancy) | 🛠 in progress |
| 08 | [Photogrammetric Produce Sizer](projects/produce_sizer) | 2 | M2 | GrabCut · Size + ripeness | [demo](https://cv237239.vercel.app/p/produce-sizer) | 🛠 in progress |
| 09 | [Pilgrim ID & Luggage-Tag Rectifier](projects/id_rectifier) | 2 | M2 | Retinex · Gray-world + gamma | [demo](https://cv237239.vercel.app/p/id-rectifier) | 🛠 in progress |
| 10 | [Desert HDR Fusion](projects/hdr_fusion) | 2 | M2 | Mertens fusion · Single-shot pseudo-HDR | [demo](https://cv237239.vercel.app/p/hdr-fusion) | 🛠 in progress |
| 11 | [Build-Your-Own ISP](projects/isp_demo) | 2 | M2 | Edge-aware demosaic · Night mode | [demo](https://cv237239.vercel.app/p/isp-demo) | 🛠 in progress |
| 12 | [AR Museum & Campus Guide](projects/ar_guide) | 2 | M2 | Natural marker · Multi-marker | [demo](https://cv237239.vercel.app/p/ar-guide) | 🛠 in progress |
| 13 | [Crop Leaf-Disease Classifier](projects/leaf_disease_classifier) | 3 | M3 | MobileNetV2 · Lesion severity | [demo](https://cv237239.vercel.app/p/leaf-disease-classifier) | 🛠 in progress |
| 14 | [Arabic Handwritten Character Classifier](projects/arabic_ocr) | 3 | M3 | CNN · Word reader | [demo](https://cv237239.vercel.app/p/arabic-ocr) | 🛠 in progress |
| 15 | [Deepfake Face-Frame Detector](projects/deepfake_detector) | 3 | M3 | CNN · Evidence map | [demo](https://cv237239.vercel.app/p/deepfake-detector) | 🛠 in progress |
| 16 | [Cairo Junction Vehicle Counter](projects/vehicle_counter) | 3 | M3+M4 | CNN classifier · Speed estimate | [demo](https://cv237239.vercel.app/p/vehicle-counter) | 🛠 in progress |
| 17 | [Crowd Density Estimator](projects/crowd_density) | 3 | M3+M4 | Head-blob counting · CNN density map | [demo](https://cv237239.vercel.app/p/crowd-density) | 🛠 in progress |
| 18 | [Medical Image Screening Classifier](projects/medical_screening) | 3 | M3 | Class-weighted · Occlusion map | [demo](https://cv237239.vercel.app/p/medical-screening) | 🛠 in progress |

Milestones: M1 Classical toolkit · M2 Camera & image pipeline · M3 Deep vision · M4 Motion & segmentation.

## How the variations are compared
Every project exposes the same `run(images, {"variant": ...})` function, so the baseline and its variations
run on the **same inputs** and report the **same metrics**. Each README's variations table lists what changes,
the result on my test set, and a short discussion of where each one wins and fails.

## Repository layout

```
cvkit/        shared utils: image I/O, the CVResult type, the FastAPI router factory
projects/     one folder per catalog project (core.py · main.py · api.py · tests/ · samples/ · notebooks/)
backend/      FastAPI app that serves every project (runs on my PC behind a tunnel)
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

## Built with
Python · OpenCV · NumPy · FastAPI · PyTorch (Tier 3 training) · ONNX Runtime · Next.js on Vercel —
CSE381 Computer Vision, MSA University

Licensed under the [MIT License](LICENSE).
