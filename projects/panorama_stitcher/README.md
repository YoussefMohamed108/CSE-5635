# Campus Panorama Stitcher

> CSE381/CSE5635 Computer Vision portfolio · project 03 · catalog #3 · Tier 1 · Foundational
> **Status: planned** · [Live demo](https://cse-5635.vercel.app/p/panorama-stitcher)

Stitches several overlapping photos of a landmark or the MSA campus into one wide panorama.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: RANSAC inlier ratio per pair (e.g. 142/158 = 89.9%)._

## How it works
SIFT detect+match → ratio test → RANSAC homography → inverse warping → feather blending (3+ images)

**Input:** 2–6 overlapping photos (~40% overlap), left to right
**Data:** Self-captured photo series with ~40% overlap
**Stretch goal:** Automatic pairwise ordering for N unordered images

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/panorama_stitcher/requirements.txt
python -m projects.panorama_stitcher.main projects/panorama_stitcher/samples/1.jpg projects/panorama_stitcher/samples/2.jpg projects/panorama_stitcher/samples/3.jpg
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
