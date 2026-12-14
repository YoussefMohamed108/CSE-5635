# CSE381/CSE5635 Portfolio Plan: all 18 projects, with variations, on one website

**Live site:** https://cv237239.vercel.app/ · **Deadline:** Sunday 20 December 2026 (then TA review) · Solo.

Every project in the 18-project catalog is built with the course **baseline** plus **two creative variations**.
All of them sit behind one Next.js site on Vercel with a project switcher and a variation picker. The Python
backend runs on my PC behind an ngrok tunnel; when it is off, pages show saved outputs.

## 1. Projects and variations

The full list, with each variation's idea, lives in [`docs/projects.json`](projects.json) and the root README table.
The first variant of every project is the catalog baseline; the other two are mine.

## 2. Architecture

```
Browser ──► Vercel: Next.js (web/) ──► /api/cv/<slug>/process proxy (adds X-CV-Key)
                                            │  ngrok tunnel (fixed free dev domain)
                                            ▼
                                  PC: FastAPI (backend/main.py)
                                            ▼
                         projects/<folder>/core.py  run(images, {"variant": ..., ...}) -> CVResult
```

- One contract for every project (`cvkit/api.py`): multipart `files` + `params` JSON in,
  `{images: [{label, src}], metrics, notes}` out. The site renders any project with the same component.
- `params.variant` selects the variation. The website's **Variation** dropdown is built from the project's
  `variants` list, so adding a variation needs no frontend code.
- Saved outputs in `web/public/samples/<slug>/` are shown when the backend is offline.
- Tier 3 models are trained on a free Kaggle/Colab GPU (or the PC), exported to ONNX (< ~15 MB) and loaded by
  `core.py` with ONNX Runtime. Datasets are never committed.

## 3. Workflow for each project (keeps the repo coordinated)

Each project only touches its own files, so several can be built in parallel without conflicts:

| File | What goes there |
|------|-----------------|
| `projects/<folder>/core.py` | `run()` with all three variants; pure functions, no I/O |
| `projects/<folder>/tests/` | Tests on synthetic or bundled samples, one per variant at least |
| `projects/<folder>/samples/` | Small sample inputs (< 1 MB each) and `demo.gif` |
| `projects/<folder>/README.md` | Result line, variations table filled in + a short discussion of the differences |
| `projects/<folder>/train.py`, `notebooks/` | Tier 3 only: training script / Kaggle notebook, ONNX export |
| `web/lib/projects/<slug>.ts` | Set `status: "live"`, add `samples`, optional extra `options` |
| `web/public/samples/<slug>/` | 2–3 saved outputs for the offline fallback |

Conventions:
- Branch `project/<NN>-<slug>` (e.g. `project/04-coin-counter`), one PR per project or per small batch.
- Commit messages start with the folder name: `coin_counter: add watershed variant`.
- Before pushing: `pytest projects/<folder>` and, if `web/` changed, `npm run lint && npm run build` in `web/`.
- The root README table and this plan are updated by the integration step, not by each project.

## 4. Schedule

| Day | Work |
|-----|------|
| Mon 14 Dec | Restructure for 18 projects + variations; scanner variants done; start all project batches |
| Tue 15 – Thu 17 Dec | Build projects in parallel batches: Tier 1 (#2–#6), Tier 2 (#7–#12), Tier 3 classifiers (#13, #14, #18), Tier 3 detection (#15–#17); Tier 3 training runs on Kaggle GPUs |
| Fri 18 Dec | Finish remaining variants, real-photo evaluation, results tables |
| Sat 19 Dec | Polish: GIFs, result lines, sample outputs, every page checked on the live site |
| Sun 20 Dec | Buffer, test from a clean clone, `v1.0` release |

## 5. Backend on the PC

1. `py -3.12 -m venv .venv`, activate, `pip install -r requirements.txt` (plus `onnxruntime` for Tier 3).
2. Copy `.env.example` to `.env` and set a long random `CV_API_KEY`.
3. ngrok: `ngrok config add-authtoken <token>`; the free plan's dev domain stays the same across restarts.
4. `.\backend\run_windows.ps1 -Domain <your-domain>.ngrok-free.app`
5. In Vercel set `CV_BACKEND_URL=https://<your-domain>.ngrok-free.app` and the same `CV_API_KEY`.

## 6. How this meets the portfolio guide

| Guide requirement | Where it's met |
|-------------------|----------------|
| README: what/why, GIF, how to run, one-line result | Every project README (same template) + root README |
| `requirements.txt` with exact versions | Root and every project folder, pinned |
| `.gitignore` for datasets, caches, checkpoints, media | Root `.gitignore` |
| Code in ≥ 2 files | `core.py` + `main.py` + `api.py` per project |
| MIT LICENSE | Root `LICENSE` |
| No secrets committed | `.env` and Vercel env vars only; `.env.example` placeholders |
| Shared utils module | `cvkit/` |
| Browser demo | The live site, every project |
| Quantitative evaluation | Result line + variations table per project |
