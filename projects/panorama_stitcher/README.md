# Campus Panorama Stitcher

> CSE381/CSE5635 Computer Vision portfolio · catalog #03 · Tier 1 · Foundational
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/panorama-stitcher)**

Stitches 2–6 overlapping photos of a landmark or the MSA campus (given left to right) into one wide panorama.

| Planar (baseline) | Cylindrical | Multi-band blend |
|---|---|---|
| ![planar](../../web/public/samples/panorama-stitcher/planar.jpg) | ![cyl](../../web/public/samples/panorama-stitcher/cylindrical.jpg) | ![mb](../../web/public/samples/panorama-stitcher/multiband.jpg) |

Inlier matches between photos 1 and 2: ![matches](../../web/public/samples/panorama-stitcher/matches.jpg)

## Result
On the bundled synthetic series (3 photos, 25° apart, 640×480, f = 600 px): RANSAC inlier ratio
121/231 = 52.4% (pair 1–2) and 139/254 = 54.7% (pair 2–3). The planar panorama width is within 3% of
the value geometry predicts, and the cylindrical variant recovers the focal length as 603.7 px (true 600).
_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/panorama-stitcher)._

The ratio is only ~55% because the synthetic buildings have rows of identical windows: many matches
pass the ratio test but point at the *neighbouring* window, and RANSAC correctly rejects them.

## How it works (study guide)
Code: [`core.py`](core.py).

| # | Step | OpenCV call | Why |
|---|------|-------------|-----|
| 1 | Keypoints + descriptors | `cv2.SIFT_create().detectAndCompute` | SIFT finds blob-like corners at several scales and describes each with a 128-D gradient histogram, so the same corner matches across photos even after zoom/rotation. |
| 2 | Match + ratio test | `cv2.BFMatcher(NORM_L2).knnMatch(k=2)`, keep `d1 < 0.75·d2` | If the best and second-best matches are similar, the match is ambiguous (repeating windows). Lowe's ratio test throws those away. |
| 3 | Robust homography | `cv2.findHomography(..., cv2.RANSAC, 4.0)` | Fit H from random sets of 4 matches; keep the H that most matches agree with (within 4 px). Those are the **inliers**, our metric. |
| 4 | Chain to the middle photo | `T[k] = T[k-1] @ H[k-1]` | Warping onto the middle photo halves the distortion at the ends compared with warping onto the first. |
| 5 | Canvas | `cv2.perspectiveTransform` of the corners | The bounding box of all warped corners gives the panorama size and a translation so nothing has negative coordinates. |
| 6 | Inverse warping | `cv2.warpPerspective` | For each *output* pixel, look up where it comes from in the source. Forward mapping would leave holes. |
| 7 | Feather blending | `cv2.distanceTransform` | Each photo's weight is its distance to its own border, so in an overlap the weights cross-fade smoothly. |

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on the synthetic series |
|-----|-----------|--------------|--------------------------------|
| `planar` | Planar (baseline) | Steps 1–7 | 1594×702 px; edges stretched and bow-tie shaped |
| `cylindrical` | Cylindrical | Estimate the focal length from the homographies (same closed form as OpenCV's `detail::focalsFromHomography`), warp each photo onto a cylinder with `cv2.remap` (x = f·tan θ + cx), then align neighbours with a **translation only** (median shift of RANSAC inliers) | 1110×480 px (30% narrower, no stretching); f = 603.7 px vs 600 true |
| `multiband` | Multi-band blend | Same geometry as planar, but each photo owns a hard region (largest feather weight) and the photos are mixed **per Laplacian-pyramid level** with a Gaussian pyramid of those regions | 13× fewer half-transparent "ghost" pixels when an object moves between shots (654 vs 8799, see tests) |

**Discussion.** The planar baseline is exact for a camera that only rotates, but a flat projection needs tan(angle) of width, so beyond about 120° of total pan it explodes, and even at 106° here the outer photos are visibly stretched. The cylindrical variant trades straight lines (they bend slightly on a cylinder) for linear growth in width, and because a pure pan becomes a pure horizontal shift it needs only 2 parameters per pair instead of 8, which is more robust when there are few matches. Its weak point is the focal length: if it is wrong, the shifts no longer explain the overlap and seams appear, which is why it is estimated from the homographies instead of guessed. Multi-band blending does not change *where* pixels go, only *how* overlaps are mixed: the feather baseline averages overlapping photos, so anything that moved between shots (people, cars) appears as a semi-transparent ghost, while multi-band takes sharp details from one photo and spreads only the low-frequency colour across the seam, hiding exposure differences without ghosts. For a campus walk-around I would combine cylindrical geometry with multi-band blending; OpenCV's own `Stitcher` does essentially that.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/panorama_stitcher/requirements.txt
python -m projects.panorama_stitcher.main projects/panorama_stitcher/samples/view_*.jpg --variant cylindrical
```
Outputs go to `outputs/panorama_stitcher/`. Regenerate the synthetic series with
`python -m projects.panorama_stitcher.samples.make_sample`; run the tests with `pytest projects/panorama_stitcher`.

## What I learned
Feature matching produces many confident-looking wrong matches on repetitive facades, and RANSAC is what turns them into a usable homography. I also learned that the projection surface (planar vs cylindrical) and the blending method decide how the result looks far more than the matcher does.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
