# Bubble-Sheet Exam Grader

> CSE381/CSE5635 Computer Vision portfolio · catalog #05 · Tier 1 · Foundational
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/bubble-sheet-grader)**

Grades photographed multiple-choice bubble sheets against an answer key, with per-question item analysis.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Per-bubble read accuracy over 10–20 volunteer sheets (e.g. 99.4%)._

## How it works
4 corner markers → homography rectify → adaptive threshold → bubble contours → fill ratio → score vs key

**Input:** one photo of a filled bubble sheet (template in samples/)
**Data:** Your own printed template, filled by volunteers

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `standard` | Standard grading | Fill ratio vs answer key | _TODO_ |
| `review` | Ambiguity review | Flags double or faint marks instead of guessing | _TODO_ |
| `analytics` | Item analysis | Per-question facility heat-map across a batch | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/bubble_sheet_grader/requirements.txt
python -m projects.bubble_sheet_grader.main projects/bubble_sheet_grader/samples/example.jpg --variant standard
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
