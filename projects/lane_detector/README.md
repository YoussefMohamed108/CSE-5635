# Ring-Road Lane Detector

> CSE381/CSE5635 Computer Vision portfolio · catalog #02 · Tier 1 · Foundational
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/lane-detector)**

Classical, explainable lane-marking detector for dashcam footage that a regulator could audit line by line.
Every step is a standard OpenCV call with a reason you can state in one sentence, so there is no black box.

| Baseline (day) | Curved lanes | Bird's-eye view | Night mode |
|---|---|---|---|
| ![hough](../../web/public/samples/lane-detector/hough-day.jpg) | ![curved](../../web/public/samples/lane-detector/curved.jpg) | ![bev](../../web/public/samples/lane-detector/curved-birdseye.jpg) | ![night](../../web/public/samples/lane-detector/night.jpg) |

## Result
On the bundled synthetic frames: both lanes found on day frames by all three variants, curve radius
measured at 150 m against a true 146 m (3% error), and on dark frames night mode finds both lanes on
5/5 seeds where the baseline finds 0/5.
_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/lane-detector)._

## How it works (study guide)
Code: [`core.py`](core.py). Each step lists the OpenCV call and the intuition.

| # | Step | OpenCV call | Why |
|---|------|-------------|-----|
| 1 | Grayscale + blur | `cv2.cvtColor`, `cv2.GaussianBlur(5x5)` | Lane paint differs from asphalt in brightness; blur stops Canny firing on road texture. |
| 2 | Edges | `cv2.Canny(50, 150)` | Paint stripes have two strong edges. Hysteresis keeps weak edges only if they touch strong ones. |
| 3 | Region of interest | `cv2.fillPoly` + `cv2.bitwise_and` | A trapezoid in front of the car: removes sky, trees and the bonnet. |
| 4 | Line segments | `cv2.HoughLinesP` | Each edge pixel votes for the lines through it; segments with enough votes survive. |
| 5 | Left/right split | slope sign | Image *y* grows downward, so the left line has negative slope ("/") and the right positive ("\\"). Near-horizontal segments (shadows) are dropped. |
| 6 | One line per side | `np.polyfit(y, x, 1)` weighted by length | Fit *x* as a function of *y*, because lane lines are near-vertical and *y = f(x)* would blow up. |
| 7 | Lane offset | lane width = 3.7 m | The gap between the lines at the bottom gives metres-per-pixel, so the car's offset from the lane centre is in metres. Over 0.5 m raises a **departure warning**. |
| 8 | Video smoothing | `LaneTracker` (EMA) | `new = 0.3·this frame + 0.7·previous`. Removes jitter and bridges frames where a dashed line is missing. |

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on the synthetic frames |
|-----|-----------|--------------|--------------------------------|
| `hough` | Hough lines (baseline) | Steps 1–7 above | Both lanes on day frames; on the bend the right line cuts the curve; 0/5 at night |
| `curved` | Curved lanes | Mask paint pixels (colour + Sobel-x), **warp to a bird's-eye view** with `cv2.getPerspectiveTransform`/`warpPerspective`, find line bases with a column histogram, follow each line with 9 **sliding windows**, fit **x = ay² + by + c**, draw the lane and warp it back with the inverse homography | Radius 150 m vs true 146 m; reports turn direction |
| `night` | Night mode | Before Hough: blur, **CLAHE** on the L channel, a **white top-hat** to keep thin bright structures, then an **HSV** test (white = unsaturated, yellow = hue 12–40) | Both lanes on 5/5 dark frames |

**Discussion.** The baseline is the easiest to audit and is accurate on straight roads, but it assumes straight lanes: on a bend the fitted line follows the near part of the curve and then cuts across it, so the lane polygon is wrong far ahead (visible on the bend sample). The curved variant fixes that by moving to a top-down view where both lines are parallel and a parabola is a good model; that also gives curvature in metres, which a Hough line cannot. Its cost is a one-off calibration of the road trapezoid (`BEV_SRC`) for the camera mounting, and it is more sensitive to anything painted on the road between the lines. Night mode changes only *what is fed to Hough*: with fixed Canny thresholds, a dark frame has gradients too weak to pass, so the baseline sees nothing; CLAHE and the top-hat rescale contrast locally and the colour test throws out bright but non-paint pixels. I would ship the baseline + night switch for a motorway (straight, auditable) and the curved variant for the ring-road ramps.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/lane_detector/requirements.txt
python -m projects.lane_detector.main projects/lane_detector/samples/road_curved.jpg --variant curved
python -m projects.lane_detector.main --video my_dashcam.mp4 --variant night   # % of frames with both lanes
```
Outputs go to `outputs/lane_detector/`. Regenerate the synthetic frames with
`python -m projects.lane_detector.samples.make_sample`; run the tests with `pytest projects/lane_detector`.

## What I learned
A straight-line Hough fit looks convincing on a straight road and quietly goes wrong on a bend, which is why the bird's-eye view and the polynomial fit matter. Night frames showed me that most of the work is in the thresholding step: once the lane pixels are separated cleanly, every later stage just works.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
