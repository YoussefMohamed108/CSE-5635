# Campus Panorama Stitcher

> CSE381/CSE5635 Computer Vision portfolio · catalog #03 · Tier 1 · Foundational
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/panorama-stitcher)**

Stitches several overlapping photos of a landmark or the MSA campus into one wide panorama.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: RANSAC inlier ratio per pair (e.g. 142/158 = 89.9%)._

## How it works
SIFT detect+match → ratio test → RANSAC homography → inverse warping → feather blending (3+ images)

**Input:** 2–6 overlapping photos (~40% overlap), left to right
**Data:** Self-captured photo series with ~40% overlap

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `planar` | Planar (baseline) | Homography warp onto the middle image | _TODO_ |
| `cylindrical` | Cylindrical | Cylindrical projection first; less stretching for wide pans | _TODO_ |
| `multiband` | Multi-band blend | Laplacian-pyramid blending instead of feathering | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/panorama_stitcher/requirements.txt
python -m projects.panorama_stitcher.main projects/panorama_stitcher/samples/1.jpg projects/panorama_stitcher/samples/2.jpg projects/panorama_stitcher/samples/3.jpg --variant planar
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
