# Computer Vision Portfolio · CSE381/CSE5635

Ten computer-vision projects from **CSE381/CSE5635 Computer Vision** (MSA University), from classical
geometry to a transfer-learned CNN, behind **one website with a project switcher** so anyone can upload
an image and run each project live.

**Live site:** _coming soon (Vercel)_ · **Plan & architecture:** [docs/PLAN.md](docs/PLAN.md)

| # | Project | Catalog | Tier | Course milestone | Status |
|---|---------|---------|------|------------------|--------|
| 01 | [Document & ID Scanner](projects/document_scanner) | #1 | 1 | M1 Classical toolkit | ✅ working |
| 02 | [Ring-Road Lane Detector](projects/lane_detector) | #2 | 1 | M1 Classical toolkit | planned |
| 03 | [Campus Panorama Stitcher](projects/panorama_stitcher) | #3 | 1 | M2 Camera & image pipeline | planned |
| 04 | [Egyptian Coin Counter](projects/coin_counter) | #4 | 1 | M1 Classical toolkit | planned |
| 05 | [Bubble-Sheet Exam Grader](projects/bubble_sheet_grader) | #5 | 1 | M1 Classical toolkit | planned |
| 06 | [Build-Your-Own ISP](projects/isp_demo) | #11 | 2 | M2 Camera & image pipeline | planned |
| 07 | [Desert HDR Fusion](projects/hdr_fusion) | #10 | 2 | M2 Camera & image pipeline | planned |
| 08 | [Photogrammetric Produce Sizer](projects/produce_sizer) | #8 | 2 | M2 Camera & image pipeline | planned |
| 09 | [Smart Parking Occupancy](projects/parking_occupancy) | #7 | 2 | M4 Motion & segmentation | planned |
| 10 | [Crop Leaf-Disease Classifier](projects/leaf_disease_classifier) ⭐ capstone | #13 | **3** | M3 Deep vision | planned |

Each project folder has its own README (what/why, demo GIF, one-line result, how to run, what I learned),
`requirements.txt`, a `core.py` pipeline, a `main.py` CLI, an `api.py` web endpoint and tests.

## Repository layout

```
cvkit/        shared utils: image I/O, the CVResult type, the FastAPI router factory
projects/     one folder per project (core.py · main.py · api.py · tests/ · samples/ · notebooks/)
backend/      FastAPI app that serves every project (runs on my PC, exposed by a tunnel)
web/          Next.js site on Vercel: home grid, project switcher, upload-and-run demo per project
docs/         PLAN.md (architecture, build order) and projects.json (project metadata)
```

## How to run

```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m projects.document_scanner.main projects/document_scanner/samples/synthetic_page.jpg
pytest
```

Run the website locally against the backend:

```bash
uvicorn backend.main:app --port 8000          # terminal 1, repository root
cd web && cp .env.example .env.local && npm install && npm run dev   # terminal 2
```

Then open http://localhost:3000 and use the switcher at the top to move between projects.

## Built with
Python · OpenCV · NumPy · FastAPI · PyTorch (project 10) · Next.js on Vercel — CSE381 Computer Vision, MSA University

Licensed under the [MIT License](LICENSE).
