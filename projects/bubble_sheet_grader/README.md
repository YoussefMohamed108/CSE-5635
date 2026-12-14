# Bubble-Sheet Exam Grader

> CSE381/CSE5635 Computer Vision portfolio · project 05 · catalog #5 · Tier 1 · Foundational
> **Status: planned** · [Live demo](https://cse-5635.vercel.app/p/bubble-sheet-grader)

Grades photographed multiple-choice bubble sheets against an answer key, with per-question item analysis.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Per-bubble read accuracy over 10–20 volunteer sheets (e.g. 99.4%)._

## How it works
4 corner markers → homography rectify → adaptive threshold → bubble contours → fill ratio → score vs key

**Input:** one photo of a filled bubble sheet (template in samples/)
**Data:** Your own printed template, filled by volunteers
**Stretch goal:** Flag ambiguous / double marks for manual review

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/bubble_sheet_grader/requirements.txt
python -m projects.bubble_sheet_grader.main projects/bubble_sheet_grader/samples/example.jpg
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
