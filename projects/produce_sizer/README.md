# Photogrammetric Produce Sizer

> CSE381/CSE5635 Computer Vision portfolio · project 08 · catalog #8 · Tier 2 · Intermediate
> **Status: planned** · [Live demo](https://cse-5635.vercel.app/p/produce-sizer)

Measures the real size of fruit or produce from one calibrated photo, for quality grading.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Mean absolute size error vs calliper (e.g. 1.9 mm)._

## How it works
camera calibration (once) → reference object → Otsu/GrabCut segmentation → back-project to mm

**Input:** one photo of produce next to a reference card on a flat surface
**Data:** Self-captured photos of produce next to a ruler/reference card
**Stretch goal:** Ripeness grade from colour

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/produce_sizer/requirements.txt
python -m projects.produce_sizer.main projects/produce_sizer/samples/example.jpg
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
