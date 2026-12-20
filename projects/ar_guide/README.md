# AR Museum & Campus Guide

> CSE381/CSE5635 Computer Vision portfolio · catalog #12 · Tier 2 · Intermediate
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/ar-guide)** · Deployment: https://cv237239.vercel.app/

Finds a known marker or exhibit label in a photo, estimates the camera pose and anchors a 3D info overlay to it,
like a museum or campus guide that labels whatever your phone is pointed at.

| ArUco (baseline) | Multi-marker | Natural marker (ORB) |
|---|---|---|
| ![aruco](../../web/public/samples/ar-guide/aruco.jpg) | ![multi](../../web/public/samples/ar-guide/multi.jpg) | ![orb](../../web/public/samples/ar-guide/orb.jpg) |

## Result
On synthetic photos rendered with a known camera and pose: **ArUco distance error 0.2 % (601.7 vs 600.4 mm),
reprojection error 0.19 px**; with no calibration (60° field-of-view guess) still within 1 %.
Multi-marker: 3/3 markers, distances within 3 mm, mean reprojection 0.22 px. ORB label: 339 RANSAC inliers,
distance 420.0 vs 420.5 mm, reprojection 0.96 px.
_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/ar-guide)._

## How it works (study guide)
0. **Camera intrinsics K** — focal length and principal point. Best: calibrate once with a printed chessboard
   (`calibrate_camera`: `cv2.findChessboardCorners` → `cv2.cornerSubPix` → `cv2.calibrateCamera`, Zhang's
   method; `python -m projects.ar_guide.main --calibrate board*.jpg`). Fallback: `f = (w/2) / tan(FOV/2)` with a
   60° phone FOV, which is what the website uses.
1. **Find the target** in the photo (the variations below) → its corners or keypoints in pixels.
2. **2D–3D correspondences** — we know where those points are on the real object in mm (a 100 mm marker has
   corners at (±50, ±50, 0)), and where they are in the photo.
3. **Pose** — `cv2.solvePnP` finds the rotation `rvec` and translation `tvec` of the object relative to the camera.
   `SOLVEPNP_IPPE_SQUARE` is the exact solver for a square's 4 corners; `SOLVEPNP_IPPE` for any planar point set.
   Check: re-project the 3D points with `cv2.projectPoints`; the RMS distance to the detected points is the
   *reprojection error* (well under 1 px = a good pose).
4. **Render** — anything defined in the object's 3D frame can now be drawn with `cv2.projectPoints`: a wireframe
   cube standing on the target, `cv2.drawFrameAxes` (x red, y green, z blue), and an info panel tilted 30° above
   it (a text image warped onto the 4 projected panel corners with `cv2.warpPerspective`).

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Synthetic result |
|-----|-----------|--------------|------------------|
| `aruco` | ArUco (baseline) | `cv2.aruco.ArucoDetector` (DICT_4X4_50, sub-pixel corners) → first marker → `IPPE_SQUARE` | 0.2 % distance error, 0.19 px |
| `orb` | Natural marker | `cv2.ORB_create` on a reference photo of the label and on the photo, Hamming `knnMatch` + Lowe ratio 0.75, `cv2.findHomography(RANSAC)`, inliers → `IPPE` | 339 inliers, 0.1 % distance error, 0.96 px |
| `multi` | Multi-marker | Every marker gets its own pose and an overlay looked up by id in `EXHIBITS` | 3/3 markers, 0.22 px mean |

**Discussion.** ArUco markers are designed to be found: a black square with a binary code is cheap to detect,
its id comes for free, and its 4 corners are located to sub-pixel accuracy, which is why the baseline has the lowest
reprojection error. The price is that you must print and stick markers everywhere. The natural-marker variation
uses the exhibit label itself: ORB gives hundreds of corner-like keypoints, the ratio test drops ambiguous matches
and RANSAC throws away the rest, so the pose rests on ~340 points instead of 4; its error is higher (0.96 px)
because ORB keypoints are less precise than marker corners, and it needs a textured target (a plain white sign has
no keypoints) and a reference photo for each exhibit. Multi-marker shows why ids matter: one photo can contain
several exhibits and each overlay must say the right thing; with ORB you would need one matching pass per
reference image. For a campus guide I would ship ArUco/multi for signposts and ORB for artworks where a printed
marker is not allowed.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/ar_guide/requirements.txt
python -m projects.ar_guide.main projects/ar_guide/samples/desk_marker.jpg --variant aruco
python -m projects.ar_guide.main projects/ar_guide/samples/museum_wall_3_markers.jpg --variant multi
python -m projects.ar_guide.main projects/ar_guide/samples/exhibit_photo.jpg --variant orb
```
Outputs go to `outputs/ar_guide/`. Tests: `pytest projects/ar_guide`.
Print markers with `python -m projects.ar_guide.samples.make_sample --print` (print the black square at 100 mm).

## What I learned
Camera calibration and a PnP solve turn four detected corners into a full 3D pose, and ArUco's sub-pixel corners give the most accurate result. Using the exhibit label itself as a natural marker removes the printed markers, but it costs accuracy and only works on textured targets.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
