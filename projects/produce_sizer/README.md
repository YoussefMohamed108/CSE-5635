# Photogrammetric Produce Sizer

> CSE381/CSE5635 Computer Vision portfolio · catalog #08 · Tier 2 · Intermediate
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/produce-sizer)**

Measures the real size of fruit or produce from one calibrated photo, for quality grading.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Mean absolute size error vs calliper (e.g. 1.9 mm)._

## How it works
camera calibration (once) → reference object → Otsu/GrabCut segmentation → back-project to mm

**Input:** one photo of produce next to a reference card on a flat surface
**Data:** Self-captured photos of produce next to a ruler/reference card

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `otsu` | Otsu (baseline) | Global threshold segmentation | _TODO_ |
| `grabcut` | GrabCut | Graph-cut segmentation for cluttered backgrounds | _TODO_ |
| `ripeness` | Size + ripeness | Adds a hue-based ripeness grade | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/produce_sizer/requirements.txt
python -m projects.produce_sizer.main projects/produce_sizer/samples/example.jpg --variant otsu
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
