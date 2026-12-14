# CSE381/CSE5635 Portfolio Plan: 10 projects, one website

**Short answer:** yes, this works. One Next.js site on Vercel has a switcher (header dropdown + sidebar)
that moves between the ten projects. Each project page uploads an image to a Python backend, which runs
the OpenCV / PyTorch code and sends back result images and metrics. The backend runs on your PC and is
reached through a tunnel; when your PC is off, every page falls back to saved example outputs, so the
site never looks broken. The Tier 3 model can also run directly in the visitor's browser.

## 1. The ten projects

Chosen from the 18-project catalog. All four course milestones are covered, and every project can be
demoed from a single upload (no live video or webcam needed on the website).

| # | Project | Catalog | Tier | Milestone it reuses | Web input | Effort (solo) |
|---|---------|---------|------|---------------------|-----------|---------------|
| 01 | Document & ID Scanner | #1 | 1 | M1 (Canny, contours, homography) | 1 photo | ✅ done in scaffold |
| 02 | Ring-Road Lane Detector | #2 | 1 | M1 (Canny + Hough lane lab) | 1 dashcam frame (video via CLI/GIF) | 2–3 days |
| 03 | Campus Panorama Stitcher | #3 | 1 | M2 (panorama lab) | 2–6 photos | 3–4 days |
| 04 | Egyptian Coin Counter | #4 | 1 | M1 (HoughCircles) | 1 photo | 2 days |
| 05 | Bubble-Sheet Exam Grader | #5 | 1 | M1 + homography | 1 photo of a sheet | 4–5 days |
| 06 | Build-Your-Own ISP | #11 | 2 | M2 (Lab 9 mini-ISP) | 1 RAW/Bayer sample | 2–3 days |
| 07 | Desert HDR Fusion | #10 | 2 | M2 (light / ISP) | 3–5 bracketed photos | 3 days |
| 08 | Photogrammetric Produce Sizer | #8 | 2 | M2 (camera calibration lab) | 1 photo + reference card | 4 days |
| 09 | Smart Parking Occupancy | #7 | 2 | M4 (background subtraction) | 1 car-park frame | 4–5 days |
| 10 | **Crop Leaf-Disease Classifier** ⭐ | #13 | **3** | M3 (CNN + transfer learning) | 1 leaf photo | ~3 days at trimmed scope |

Effort is for the core pipeline with your lab code as the starting point. Section 5 fits it into the 20 December deadline.

### Why these and not the others
- **Demoable from an upload.** Each one runs on one image or a small set, which fits a web page and Vercel's
  4.5 MB request limit. Video projects (lane, parking) show single frames live and a GIF of the full clip.
- **Reuses your labs.** Projects 01–09 are your Labs 1–13 repackaged with a real problem attached, which is
  exactly what the portfolio guide asks for.
- **Solo-feasible data.** All data is self-captured or a clean public dataset.
- **Left out:** #6 court view (needs manual template matching; weaker demo), #9 ID rectifier (mostly
  duplicates #1), #12 AR guide (needs live webcam pose; hard to show on a website), #14–#18 (see below).

### Tier 3 pick: Crop Leaf-Disease Classifier (#13)
- **Clean, public data with no access request:** PlantVillage on Kaggle. Deepfake datasets (#15) need
  licence approval; crowd counting (#17) is the catalog's "most ambitious" option.
- **Small model that deploys anywhere:** MobileNetV2 exported to ONNX is about 9 MB, so it runs in the
  browser with ONNX Runtime Web. The flagship demo works even when your PC is off.
- **Strong story for the README:** classical colour/texture + kNN baseline vs transfer-learned CNN, with
  the accuracy delta and a confusion matrix. That is the "quantitative evaluation" the guide praises.
- **Its own stretch goal is a web demo**, which this site already provides.
- **Close alternatives:** Arabic OCR (#14) if you want document-AI (AHCD data is also clean and the model is
  tiny), or Medical Screening (#18) if you're aiming at medical-imaging MSc work. Swapping only changes
  folder 10; nothing else in the architecture moves.

## 2. Architecture

```
Visitor's browser
   │  picks a project in the switcher, uploads an image (downscaled to ≤1600 px in the browser)
   ▼
Vercel: Next.js site (web/)
   ├─ /                 grid of all 10 projects
   ├─ /p/<slug>         project page: description, upload, Run, results, prev/next
   └─ /api/cv/<slug>/process  ── server-side proxy, adds secret X-CV-Key header ──┐
                                                                                  ▼
                                       Tunnel (ngrok free dev domain, or Cloudflare Tunnel)
                                                                                  ▼
                                       Your PC: FastAPI backend (backend/main.py)
                                          └─ projects/<name>/api.py → core.run(images, params)
                                             returns {images: [label, PNG], metrics, notes}
```

**Why a proxy instead of calling the PC directly from the browser:** the backend URL and key stay secret,
there's no CORS to configure, and ngrok's browser warning page is skipped. Only `POST /<slug>/process` and
`GET /health` are forwarded; nothing else on your PC is reachable.

**One contract for all ten projects** (`cvkit/api.py`): multipart `files` (1–N images) plus a `params` JSON
string in, `{images, metrics, notes}` out. The website renders any project with the same component, so
adding a project needs no new frontend code, only an entry in `web/lib/projects.ts`.

**When the PC is off:** the header shows "Backend offline" and each page shows saved example outputs from
`web/public/samples/<slug>/`. Commit 2–3 good outputs per project as you finish it.

**Project 10 in the browser:** export the trained model to ONNX, copy it to `web/public/models/`, and run it
with `onnxruntime-web` on the page. The backend endpoint stays as the second path (and for Grad-CAM).

### Backend on your PC (setup once, about 30 minutes)
1. `py -3.12 -m venv .venv`, activate, `pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` and set a long random `CV_API_KEY`.
3. Install ngrok, sign up (free), run `ngrok config add-authtoken <token>`. The free plan gives you one
   **dev domain that stays the same across restarts**, so the Vercel setting never has to change.
   Free limits: 1 GB/month transfer and 20k requests/month, plenty for a portfolio.
4. Start both with `.\backend\run_windows.ps1 -Domain <your-domain>.ngrok-free.app`.
5. In Vercel → Project → Settings → Environment Variables set `CV_BACKEND_URL=https://<your-domain>.ngrok-free.app`
   and `CV_API_KEY` (same value), then redeploy.

**Cloudflare Tunnel instead of ngrok:** a quick tunnel (`cloudflared tunnel --url http://localhost:8000`)
gives a new random URL each restart, so you'd update the Vercel env var every time. A named tunnel keeps a
fixed URL but needs a domain on Cloudflare. ngrok's free dev domain is simpler unless you already own a domain.

**Later, if you want it always on:** the backend is plain FastAPI, so it can move to a second Vercel project
(Python runtime) or a free Hugging Face Space (which the guide already recommends for Milestone 3). Then you
only change `CV_BACKEND_URL`.

### Deploying the site
Import the repo in Vercel, set **Root Directory = `web`**, add the two env vars. Every push to `main`
redeploys, and every PR gets a preview URL.

## 3. Repository structure

```
CSE-5635/
├─ README.md               portfolio index: table of all 10 projects, live link, how to run
├─ LICENSE                 MIT
├─ requirements.txt        shared pinned runtime (NumPy, OpenCV, FastAPI)
├─ requirements-dev.txt    + pytest
├─ .env.example            backend secrets template (real .env is git-ignored)
├─ cvkit/                  shared utils module (I/O, CVResult, router factory)
├─ backend/                FastAPI app + Windows start script
├─ projects/
│  ├─ document_scanner/    reference implementation (working + tests)
│  │  ├─ README.md  requirements.txt  core.py  api.py  main.py
│  │  ├─ tests/  samples/  notebooks/
│  └─ … 9 more with the same layout (core.run raises NotImplementedError until built)
├─ web/                    Next.js site (switcher, project pages, backend proxy)
├─ tests/                  backend integration tests
├─ docs/PLAN.md, docs/projects.json
└─ .github/workflows/ci.yml  pytest + web lint/build on every push and PR
```

**One repo is confirmed OK by the TA**, as long as it reads as one coordinated portfolio (see section 5a). Each project folder is still self-contained (own README, requirements, runnable entry point), and the root README links to each, as Milestone 1 asks.

## 4. How to build each project (same 6 steps every time)
1. Port the matching lab code into `projects/<name>/core.py` → `run(images, params) -> CVResult`.
   Return labelled images and 2–4 metrics.
2. Put exploration in `notebooks/` but keep the pipeline in `core.py` (the guide wants ≥2 files, not one notebook).
3. Add a test in `tests/` with a small synthetic or bundled sample (see the document scanner tests).
4. Run `python -m projects.<name>.main <image>` and evaluate on your own data; write the one-line result.
5. Fill in the README: result line, demo GIF (record 20 seconds with ScreenToGif or ShareX), "What I learned".
6. In `web/lib/projects.ts` set `status: "live"`, add any dropdown `options`, and save 2–3 outputs to
   `web/public/samples/<slug>/` for the offline fallback. Open a PR, check the Vercel preview, merge.

## 5. Schedule: solo, due Sunday 20 December 2026

The TA reviews the repo after 20 December, so everything below fits in 7 days. To make that work:
- **Shoot all your photos in one session** on day 1 or 2: documents, coins, 10 filled bubble sheets,
  a 3-photo panorama series, 2 HDR brackets, produce next to a card, and a few car-park frames.
- **Skip stretch goals.** Each project gets its core pipeline, one metric on 10–20 of your photos, and a README.
- **Train the leaf model on a subset** (the PlantVillage tomato classes) on a free Kaggle GPU, for 3–5 epochs.

| Day | Projects | Leaf-disease track (runs alongside) |
|-----|----------|-------------------------------------|
| Mon 14 | Merge PR #1, deploy on Vercel, start backend + ngrok; 01 Scanner tested on your photos | Download PlantVillage, open a Kaggle notebook |
| Tue 15 | 04 Coin Counter, 02 Lane Detector | kNN colour/texture baseline; start MobileNetV2 training |
| Wed 16 | 05 Bubble-Sheet Grader, 06 ISP Demo | Export ONNX, wire it into the site |
| Thu 17 | 03 Panorama, 07 HDR Fusion | Confusion matrix + accuracy vs baseline in the README |
| Fri 18 | 08 Produce Sizer, 09 Parking Occupancy | |
| Sat 19 | Polish: GIFs, result lines, sample outputs, check every page on the live site | |
| Sun 20 | Buffer, test from a clean clone, tag release `v1.0` | |

## 5a. Making it look coordinated (one repo, one portfolio)
- Every project README uses the same template and header line (already in place).
- One branch + PR per project (`project/04-coin-counter`), commit messages prefixed with the project
  (`coin_counter: add HoughCircles detection`), so the history reads as a planned build.
- The root README table links every project, its live page and its one-line result; add a thumbnail
  per project on Saturday.
- Same metric style everywhere ("X on N of my photos"), same sample-output folder, same CLI flags.
- Finish with a `v1.0` GitHub release whose notes list all ten projects.

## 6. How this meets the portfolio guide

| Guide requirement | Where it's met |
|-------------------|----------------|
| README: what/why, screenshot or GIF, how to run (3–5 commands), one-line key result | Per-project README template (01 filled in); GIF + result filled per project in step 5 |
| `requirements.txt` with exact versions | Root + every project folder, all pinned |
| `.gitignore` for datasets, `__pycache__`, checkpoints, large media | Root `.gitignore` (also models and videos; samples/ allowed) |
| Code in ≥2 files, not one notebook | `core.py` + `main.py` + `api.py` per project; notebooks optional |
| LICENSE (MIT) | Root `LICENSE` |
| No API keys or personal data committed | Secrets only in `.env` / Vercel env vars, both git-ignored; `.env.example` has placeholders |
| Shared utils module (Milestone 1) | `cvkit/` |
| Browser demo (Milestone 3 recommendation) | The whole site; project 10 also runs in-browser |
| Quantitative results (Milestone 4 IoU table spirit) | Each README's result line + metrics shown on the site |
| Discoverability (LinkedIn) | One live URL with all ten demos to share |

## 7. Risks
- **PC off during grading:** saved samples cover every page; project 10 runs in-browser; move the backend to
  Hugging Face Spaces or Vercel before demo day if it matters.
- **Exposing your PC:** only the two forwarded routes reach it, every `/api` call needs the secret key, and the
  backend binds to 127.0.0.1 so only the tunnel can reach it.
- **Big uploads:** the browser downsizes to 1600 px JPEG before upload, well under Vercel's 4.5 MB limit.
- **Model size in git:** keep the ONNX file under ~15 MB or use Git LFS; never commit datasets.

## 8. Decisions
- Deadline: 20 December 2026, then the TA reviews the repo.
- Solo project, including the Tier 3 capstone.
- One repo for everything is accepted, as long as it looks coordinated (section 5a).
