# Ring-Road Lane Detector

> CSE381/CSE5635 Computer Vision portfolio · project 02 · catalog #2 · Tier 1 · Foundational
> **Status: planned** · [Live demo](https://cse-5635.vercel.app/p/lane-detector)

Classical, explainable lane-marking detector for dashcam footage that a regulator could audit line by line.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Frames with both lanes found (e.g. 92% day / 71% night)._

## How it works
grayscale+blur → Canny → trapezoid ROI → HoughLinesP → slope-based left/right split → temporal smoothing (video)

**Input:** one dashcam frame (full video runs from the CLI)
**Data:** Own dashcam clips or a public lane-detection dataset from Kaggle
**Stretch goal:** Lane-departure warning from distance to lane centre; day vs night robustness table

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/lane_detector/requirements.txt
python -m projects.lane_detector.main projects/lane_detector/samples/example.jpg
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
