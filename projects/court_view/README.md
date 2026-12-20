# Court Lines & Top-Down Tactical View

> CSE381/CSE5635 Computer Vision portfolio · catalog #06 · Tier 1 · Foundational
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/court-view)**

Detects a futsal court's line markings in one photo from the stands, matches them to the 40 × 20 m court
model, and warps the photo into a top-down tactical diagram (20 px per metre). The heat-map variation
also maps where the players stand, in metres.

| Detected court (model reprojected in yellow) | Top-down view | Player heat-map (3 frames) |
|---|---|---|
| ![detected](../../web/public/samples/court-view/template-detected.jpg) | ![top](../../web/public/samples/court-view/top-down.jpg) | ![heat](../../web/public/samples/court-view/heatmap.jpg) |

| Busy stands: baseline locks onto the railings | Busy stands: colour-segmented lines |
|---|---|
| ![fail](../../web/public/samples/court-view/template-busy-fails.jpg) | ![colour](../../web/public/samples/court-view/colour-busy-stands.jpg) |

## Result
On synthetic 1280×800 photos with known ground truth: court corners within **2.4 px** (colour) and
**3.4–4.9 px** (template) of the true corners; projected model lines sit a median **0–1 px** from the
detected line edges. Players are placed within **0.22 m** of their true position for 46 of 50 players
(the other 4 overlap a team-mate in the photo).
_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/court-view)._

## How it works (study guide)
Code: [`core.py`](core.py), court model: [`court_model.py`](court_model.py).

| # | Step | OpenCV call | Why |
|---|------|-------------|-----|
| 1 | Edges | `cv2.Canny` on the blurred grayscale photo | Painted lines are thin bright stripes: two strong parallel edges each. |
| 2 | Lines | `cv2.HoughLines` (ρ, θ) | Infinite lines, so a line half hidden by players still gets all its votes. |
| 3 | Two families | angle test (within 20° of horizontal) + merge near-duplicates | From the stands, sidelines look horizontal; goal lines and the halfway line are the rest. Merging stops one thick line counting as two candidates. |
| 4 | Match the template | for each pair of "horizontal" × pair of other lines: 4 `intersect`s → `cv2.getPerspectiveTransform` from the model corners | Each hypothesis says "these 4 lines are the outline". It is scored by projecting **all** model markings (halfway line, centre circle, penalty arcs) and counting how many land within 4 px of an edge, using one `cv2.distanceTransform` lookup per point. The wrong outline (e.g. the halfway line as a goal line) puts the circle and arcs on empty floor and scores low. |
| 5 | Confidence | score vs chance | The share of random pixels near an edge is subtracted, so a photo full of edges (noise, foliage) cannot "match" by luck. |
| 6 | Top-down | `cv2.warpPerspective` with the inverse homography × a metres → pixels scale | Every pixel of the diagram looks up where it comes from in the photo. |

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on the synthetic photos |
|-----|-----------|--------------|--------------------------------|
| `template` | Template match (baseline) | Steps 1–6 on Canny edges of the whole photo | Corners within 3.4–4.9 px with plain stands; **fails** (corners 466–672 px off) when the stands have white railings and stair aisles |
| `colour` | Colour-segmented lines | Before Hough: find the floor colour (most common hue/saturation in the lower half), keep pixels that are **white** (low saturation, bright) **and next to the floor**. Hough and scoring run on that paint mask | Corners within 2.4 px in both cases; 3× fewer edge pixels, fewer hypotheses (90–315 instead of 441) |
| `heatmap` | Position heat-map | Colour pipeline, then players = blobs on the court that are neither floor nor paint (`connectedComponentsWithStats`); each blob's **lowest point (the feet)** is projected into metres and summed as Gaussians on the diagram. Accepts several frames from a fixed camera | 9–10 of 10 players found per frame, 30 positions from 3 frames |

**Discussion.** The baseline is general: it works for any court colour and needs no tuning, but Hough only keeps the strongest lines, and in a real sports hall the stands, railings, scoreboards and advertising boards produce long straight edges that out-vote the court lines; the template score then happily matches the court model to the seat rows (see the failure image). The colour variant spends one assumption, *court lines are white paint on a uniformly coloured floor*, to throw those edges away before Hough, which made it both more robust and more precise (2.4 px vs 3.4 px, because a paint mask has one centred stripe per line instead of two edges). It would break on a court whose lines are not white or on a multi-sport floor with many line colours, where the baseline's generality wins again. The heat-map variation builds on the colour one and adds a key geometric idea: a homography is only valid for points **on the floor plane**, so the player's feet, not the centre of the blob, must be projected; using the blob centre would push far-away players metres too deep. I would ship the colour variant and add the heat-map for match analysis from a fixed camera.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/court_view/requirements.txt
python -m projects.court_view.main projects/court_view/samples/court_busy.jpg --variant colour
python -m projects.court_view.main projects/court_view/samples/frame_*.jpg --variant heatmap
```
Outputs go to `outputs/court_view/`. Regenerate the synthetic photos with
`python -m projects.court_view.samples.make_sample`; run the tests with `pytest projects/court_view`.

## What I learned
A homography from four court corners is enough to turn a side-on photo into a tactical map, but finding those corners reliably is hard when the hall is full of other straight lines. Segmenting the court colour first made line detection far more robust than tuning Hough parameters.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
