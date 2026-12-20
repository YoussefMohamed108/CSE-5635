# Bubble-Sheet Exam Grader

> CSE381/CSE5635 Computer Vision portfolio · catalog #05 · Tier 1 · Foundational
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/bubble-sheet-grader)**

Grades photographed multiple-choice bubble sheets against an answer key, with per-question item analysis
for a whole class. Print [`samples/template.png`](samples/template.png) (30 questions, A–E, four black
corner markers), fill it, and photograph it from above with all four markers visible.

| Standard grading | Ambiguity review | Item analysis (12 sheets) |
|---|---|---|
| ![standard](../../web/public/samples/bubble-sheet-grader/standard.jpg) | ![review](../../web/public/samples/bubble-sheet-grader/review.jpg) | ![heatmap](../../web/public/samples/bubble-sheet-grader/heatmap.png) |

Green ring = correct, red ring = wrong pick (thin green ring shows the right answer), orange box = flagged.

## Result
Per-bubble read accuracy **100%** (150/150 bubbles on each of 5 synthetic photos with strong perspective,
a lamp gradient, blur and noise; see tests). Filled bubbles read ≥ 0.73 ink density, empty ones ≤ 0.06,
so the 0.5 threshold has a wide margin.
_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/bubble-sheet-grader)._

## How it works (study guide)
Code: [`core.py`](core.py), layout: [`template.py`](template.py).

| # | Step | OpenCV call | Why |
|---|------|-------------|-----|
| 1 | Corner markers | `cv2.adaptiveThreshold`, `cv2.findContours(RETR_LIST)`, `approxPolyDP` → 4 corners, solidity > 0.82 | Markers are solid squares; filled bubbles are round (solidity π/4 ≈ 0.79), so they fail. `RETR_LIST` because a dark desk around the page forms one outer contour that would hide everything inside with `RETR_EXTERNAL`. |
| 2 | Rectify | `cv2.getPerspectiveTransform` + `cv2.warpPerspective` | Map the 4 marker centres to where they are on the template. Afterwards the photo *is* the template, so every bubble centre is known. |
| 3 | Ink density | `cv2.morphologyEx(MORPH_CLOSE, 41×41)` | Closing paints over marks smaller than the kernel and leaves the paper brightness (including the lamp gradient). Ink = `1 − pixel / paper`, so a mark is equally dark in shadow and light, and a light pencil mark keeps a lower value than a pen mark. |
| 4 | Fill ratio | mean ink density in the inner 75% of each bubble | The printed outline stays outside the disc; the light printed letter adds only ~0.02. |
| 5 | Score | fullest bubble per question vs the key | Below 0.15 the question is blank. |

Why not find bubbles with contours? After rectification positions are exact, while contour search would
also pick up the printed letters, numbers and smudges, and merges a bubble with a stray pen stroke.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on the synthetic sheets |
|-----|-----------|--------------|--------------------------------|
| `standard` | Standard grading | Steps 1–5: always the fullest bubble | Correct on clean sheets; on the ambiguous sheet it silently picks one bubble for 2 double marks and 1 faint mark |
| `review` | Ambiguity review | Two thresholds: ≥ 0.5 = filled, 0.15–0.5 = faint. 2+ filled → **double**, only faint → **faint**; neither is scored, both are listed and boxed for a human | Flags exactly Q4 (faint), Q8 and Q21 (double) |
| `analytics` | Item analysis | Grades a batch, then per question: **facility** p (share correct), **discrimination** D (p of the top 27% minus p of the bottom 27%), and a question × choice heat-map with the key outlined | On 12 sheets the hardest question and every score match ground truth |

**Discussion.** All three share the same reader; they differ in what they do with uncertainty. Standard grading is what a scanner at a test centre does: fast, but a student who changes an answer without erasing cleanly is graded on whichever bubble happens to have more ink, and nobody knows. Review mode gives up a few automatic points (21/30 instead of 22/30 on the ambiguous sheet) in exchange for never guessing, which is the right trade-off for a final exam where a wrong grade costs an appeal. Analytics turns the grader into a teaching tool: a question with low facility *and* low or negative discrimination (strong students got it wrong as often as weak ones) usually has an ambiguous stem or a wrong key, and the heat-map shows which distractor pulled students away. With only 12 random synthetic students the D values are noisy; a real class of 40+ gives stable numbers. I would run review mode for grading and analytics once per exam.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/bubble_sheet_grader/requirements.txt
python -m projects.bubble_sheet_grader.main projects/bubble_sheet_grader/samples/sheet_ambiguous.jpg --variant review
python -m projects.bubble_sheet_grader.main class_photos/*.jpg --variant analytics --key BDACEABDCEDABCEACBDEBCADEABCDE
```
Outputs go to `outputs/bubble_sheet_grader/`. Regenerate the template and sample photos with
`python -m projects.bubble_sheet_grader.samples.make_sample`; run the tests with `pytest projects/bubble_sheet_grader`.

## What I learned
Reading the bubbles was easy once the sheet was rectified; deciding what to do with a double or faint mark is the real design question. Flagging uncertain answers for a person instead of guessing costs a point of automation but makes the grader fair, which matters more for an exam.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
