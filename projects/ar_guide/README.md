# AR Museum & Campus Guide

> CSE381/CSE5635 Computer Vision portfolio · catalog #12 · Tier 2 · Intermediate
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/ar-guide)**

Finds a known marker in a photo, estimates the camera pose and anchors an info overlay to it.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Marker detection rate and reprojection error (px)._

## How it works
camera calibration → marker detection (ArUco / homography) → solvePnP pose → render a 3D-anchored overlay

**Input:** one photo containing a printed ArUco marker or known exhibit label
**Data:** Photos/video of printed markers around campus

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `aruco` | ArUco (baseline) | Detect ArUco marker + solvePnP | _TODO_ |
| `orb` | Natural marker | ORB matching to a photo of the exhibit label | _TODO_ |
| `multi` | Multi-marker | Different overlay per marker id | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/ar_guide/requirements.txt
python -m projects.ar_guide.main projects/ar_guide/samples/example.jpg --variant aruco
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
