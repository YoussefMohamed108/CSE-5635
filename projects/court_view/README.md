# Court Lines & Top-Down Tactical View

> CSE381/CSE5635 Computer Vision portfolio · catalog #06 · Tier 1 · Foundational
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/court-view)**

Detects a sports court's line markings in one photo and warps it into a top-down tactical diagram.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Reprojection error of court corners in the top-down view (px)._

## How it works
colour/edge line segmentation → Hough lines → match to a court template → homography → top-down warp

**Input:** one photo of a futsal/basketball court from the stands
**Data:** Photos of a campus court from the stands or a fixed camera

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `template` | Template match (baseline) | Hough lines matched to a court model | _TODO_ |
| `colour` | Colour-segmented lines | Court-line colour mask before Hough | _TODO_ |
| `heatmap` | Position heat-map | Accumulates projected positions into a top-down heat-map | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/court_view/requirements.txt
python -m projects.court_view.main projects/court_view/samples/example.jpg --variant template
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
