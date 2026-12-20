# Variations: how they differ, project by project

Every one of the 18 projects runs the course **baseline** and **two variations of my own** on the same input,
through the same `run(images, {"variant": ...})` function, so the outputs and metrics can be compared side by side.
On the [live site](https://cv237239.vercel.app/) each project page has a **Variation** dropdown that does exactly that.

This page collects every comparison in one place: an overview, the patterns that repeat across projects, and the
full table and discussion for each project (the same text as in each project's README).

## Overview

| # | Project | Variants (baseline first) | Verdict |
|---|---------|---------------------------|---------|
| 01 | [Document & ID Scanner](#01) | `contour` · `hough` · `receipt` | I would ship the Hough corners with contour as a cross-check, and receipt mode as the output stage for anything printed on thin paper. |
| 02 | [Ring-Road Lane Detector](#02) | `hough` · `curved` · `night` | I would ship the baseline + night switch for a motorway (straight, auditable) and the curved variant for the ring-road ramps. |
| 03 | [Campus Panorama Stitcher](#03) | `planar` · `cylindrical` · `multiband` | For a campus walk-around I would combine cylindrical geometry with multi-band blending; OpenCV's own `Stitcher` does essentially that. |
| 04 | [Egyptian Coin Counter](#04) | `hough` · `watershed` · `colour` | I would ship the colour check, and use watershed's inscribed-circle radius instead of the Hough radius if the coins are often in piles. |
| 05 | [Bubble-Sheet Exam Grader](#05) | `standard` · `review` · `analytics` | I would run review mode for grading and analytics once per exam. |
| 06 | [Court Lines & Top-Down Tactical View](#06) | `template` · `colour` · `heatmap` | I would ship the colour variant and add the heat-map for match analysis from a fixed camera. |
| 07 | [Smart Parking Occupancy](#07) | `edges` · `mog2` · `texture` | It is the one I would ship for an outdoor single camera, with MOG2 kept for indoor garages where the light never changes. |
| 08 | [Photogrammetric Produce Sizer](#08) | `otsu` · `grabcut` · `ripeness` | I would ship GrabCut + the ripeness grade together. |
| 09 | [Pilgrim ID & Luggage-Tag Rectifier](#09) | `clahe` · `retinex` · `grayworld` | For OCR I would ship retinex; for a photo meant for a human, CLAHE looks most natural. |
| 10 | [Desert HDR Fusion](#10) | `debevec` · `mertens` · `single` | For a phone app I would ship Mertens; for anything that needs real radiance (e.g. measuring glare), Debevec. |
| 11 | [Build-Your-Own ISP](#11) | `bilinear` · `malvar` · `night` | A real phone does both: an edge-aware demosaic and a denoise tuned to the ISO, so I would ship Malvar with night mode switched on in low light. |
| 12 | [AR Museum & Campus Guide](#12) | `aruco` · `orb` · `multi` | For a campus guide I would ship ArUco/multi for signposts and ORB for artworks where a printed marker is not allowed. |
| 13 | [Crop Leaf-Disease Classifier](#13) | `knn` · `cnn` · `severity` | I would ship the CNN for the diagnosis with severity next to it, and keep kNN as the fallback that works offline. |
| 14 | [Arabic Handwritten Character Classifier](#14) | `hog_svm` · `cnn` · `word` | I would ship the CNN as the classifier behind the word reader. |
| 15 | [Deepfake Face-Frame Detector](#15) | `fft` · `cnn` · `occlusion` | I would ship the CNN with the occlusion map on, and keep the FFT score as a cheap second opinion that flags frames where the two disagree. |
| 16 | [Cairo Junction Vehicle Counter](#16) | `mog2` · `cnn` · `speed` | For a real deployment I would ship MOG2 + CNN for counting and turn speed on only for cameras that have been calibrated. |
| 17 | [Crowd Density Estimator](#17) | `texture` · `blobs` · `cnn` | I would ship the CNN for counts and keep the zone logic, which is the part that turns a number into a safety decision, the same for all three. |
| 18 | [Medical Image Screening Classifier](#18) | `cnn` · `weighted` · `occlusion` | I would ship the weighted model with the occlusion map shown next to every positive result. |

## Patterns across the 18 projects

The variations fall into a few kinds of change. Seeing them side by side is the most useful part of the comparison:

1. **Swap the core algorithm, keep the question.** Hough corners vs contours (#1), watershed vs HoughCircles (#4),
   cylindrical vs planar warping (#3), Mertens vs Debevec (#10), Malvar vs bilinear demosaicing (#11), ORB natural
   markers vs ArUco (#12). The trade-off is almost always **precision under ideal conditions vs robustness when an
   assumption breaks** (a covered corner, touching coins, a wide pan).
2. **Change the input before the same algorithm.** Night mode (#2) and colour-segmented lines (#6) feed Hough a
   cleaner image; receipt mode (#1), retinex (#9) and colour variance (#7) divide out the illumination first. These
   variants spend one **explicit assumption** (white paint on a uniform floor, shadows are multiplicative) to remove
   most failures, and fail exactly where that assumption is false.
3. **Local vs global corrections.** Retinex and CLAHE vs gray-world (#9), bilateral tone mapping vs a single curve
   (#10): a global correction can neutralise a colour cast but can never fix a shadow over half the image.
4. **Hand-crafted features vs learned features.** kNN on colour/LBP (#13), HOG+SVM (#14), FFT spectrum (#15),
   edge texture (#17) vs a transfer-learned CNN. The classical baselines are tiny, explainable and run without a GPU;
   the CNNs win clearly on the real datasets (PlantVillage 96.9% vs 55.3%, AHCD 94.5% vs 83.6%, ShanghaiTech B
   MAE 12.0 vs 75.2, 140k faces AUC 1.00 vs 0.45) but are harder to audit.
5. **Answer a different question with the same pipeline.** Ambiguity review and item analysis (#5), position
   heat-map (#6), lesion severity (#13), word reader (#14), speed estimate (#16): the detection stays the same, the
   output becomes more useful to a person.
6. **Explain the decision instead of changing it.** Occlusion maps (#15, #18) don't change a single prediction, but
   they show whether the model looks at the right region, which is what makes a classifier trustworthy.

## How the numbers were measured
Results come from each project's `samples/make_sample.py`, which renders synthetic inputs with **known ground truth**,
so every number here is reproducible from a clean clone with `pytest`. Tier 3 rows also report each project's public
dataset, measured with the trained models in `projects/<folder>/models/` (`train.py`, or the Kaggle notebook);
each README also has a line for results on my own photos.

## Project by project

<a id="01"></a>
### 01 · Document & ID Scanner

Tier 1 · Foundational · [project folder](../projects/document_scanner) · [live demo](https://cv237239.vercel.app/p/document-scanner)

| Key | Variation | What changes | Result on the synthetic sample |
|-----|-----------|--------------|--------------------------------|
| `contour` | Contour (baseline) | Largest contour that approximates to 4 convex corners | Corners within 12 px of truth |
| `hough` | Hough corners | Corners are intersections of the outermost near-horizontal and near-vertical Hough lines | Corners within 15 px; still rectifies with a corner covered |
| `receipt` | Receipt mode | Same corners, but the scan divides by a blurred background before Otsu thresholding | Clean binary scan under uneven light |

The contour baseline is the most precise when all four corners are visible, but it needs a closed outline: a thumb over a corner or a torn page breaks the 4-point approximation and it falls back to a loose bounding box. The Hough variation only needs each edge to be mostly visible, so it handles covered corners, at the cost of a few pixels of accuracy and confusion when the background has strong straight lines (tables, tiles). Receipt mode changes the output stage rather than detection: dividing by the background flattens shadows that adaptive thresholding turns into black blotches, which matters most for long receipts shot under a desk lamp. I would ship the Hough corners with contour as a cross-check, and receipt mode as the output stage for anything printed on thin paper.

<a id="02"></a>
### 02 · Ring-Road Lane Detector

Tier 1 · Foundational · [project folder](../projects/lane_detector) · [live demo](https://cv237239.vercel.app/p/lane-detector)

| Key | Variation | What changes | Result on the synthetic frames |
|-----|-----------|--------------|--------------------------------|
| `hough` | Hough lines (baseline) | Steps 1–7 above | Both lanes on day frames; on the bend the right line cuts the curve; 0/5 at night |
| `curved` | Curved lanes | Mask paint pixels (colour + Sobel-x), **warp to a bird's-eye view** with `cv2.getPerspectiveTransform`/`warpPerspective`, find line bases with a column histogram, follow each line with 9 **sliding windows**, fit **x = ay² + by + c**, draw the lane and warp it back with the inverse homography | Radius 150 m vs true 146 m; reports turn direction |
| `night` | Night mode | Before Hough: blur, **CLAHE** on the L channel, a **white top-hat** to keep thin bright structures, then an **HSV** test (white = unsaturated, yellow = hue 12–40) | Both lanes on 5/5 dark frames |

**Discussion.** The baseline is the easiest to audit and is accurate on straight roads, but it assumes straight lanes: on a bend the fitted line follows the near part of the curve and then cuts across it, so the lane polygon is wrong far ahead (visible on the bend sample). The curved variant fixes that by moving to a top-down view where both lines are parallel and a parabola is a good model; that also gives curvature in metres, which a Hough line cannot. Its cost is a one-off calibration of the road trapezoid (`BEV_SRC`) for the camera mounting, and it is more sensitive to anything painted on the road between the lines. Night mode changes only *what is fed to Hough*: with fixed Canny thresholds, a dark frame has gradients too weak to pass, so the baseline sees nothing; CLAHE and the top-hat rescale contrast locally and the colour test throws out bright but non-paint pixels. I would ship the baseline + night switch for a motorway (straight, auditable) and the curved variant for the ring-road ramps.

<a id="03"></a>
### 03 · Campus Panorama Stitcher

Tier 1 · Foundational · [project folder](../projects/panorama_stitcher) · [live demo](https://cv237239.vercel.app/p/panorama-stitcher)

| Key | Variation | What changes | Result on the synthetic series |
|-----|-----------|--------------|--------------------------------|
| `planar` | Planar (baseline) | Steps 1–7 | 1594×702 px; edges stretched and bow-tie shaped |
| `cylindrical` | Cylindrical | Estimate the focal length from the homographies (same closed form as OpenCV's `detail::focalsFromHomography`), warp each photo onto a cylinder with `cv2.remap` (x = f·tan θ + cx), then align neighbours with a **translation only** (median shift of RANSAC inliers) | 1110×480 px (30% narrower, no stretching); f = 603.7 px vs 600 true |
| `multiband` | Multi-band blend | Same geometry as planar, but each photo owns a hard region (largest feather weight) and the photos are mixed **per Laplacian-pyramid level** with a Gaussian pyramid of those regions | 13× fewer half-transparent "ghost" pixels when an object moves between shots (654 vs 8799, see tests) |

**Discussion.** The planar baseline is exact for a camera that only rotates, but a flat projection needs tan(angle) of width, so beyond about 120° of total pan it explodes, and even at 106° here the outer photos are visibly stretched. The cylindrical variant trades straight lines (they bend slightly on a cylinder) for linear growth in width, and because a pure pan becomes a pure horizontal shift it needs only 2 parameters per pair instead of 8, which is more robust when there are few matches. Its weak point is the focal length: if it is wrong, the shifts no longer explain the overlap and seams appear, which is why it is estimated from the homographies instead of guessed. Multi-band blending does not change *where* pixels go, only *how* overlaps are mixed: the feather baseline averages overlapping photos, so anything that moved between shots (people, cars) appears as a semi-transparent ghost, while multi-band takes sharp details from one photo and spreads only the low-frequency colour across the seam, hiding exposure differences without ghosts. For a campus walk-around I would combine cylindrical geometry with multi-band blending; OpenCV's own `Stitcher` does essentially that.

<a id="04"></a>
### 04 · Egyptian Coin Counter

Tier 1 · Foundational · [project folder](../projects/coin_counter) · [live demo](https://cv237239.vercel.app/p/coin-counter)

| Key | Variation | What changes |
|-----|-----------|--------------|
| `hough` | HoughCircles (baseline) | Steps 1–6 |
| `watershed` | Watershed | Foreground = LAB colour distance from the paper (Otsu), holes filled. `cv2.distanceTransform` turns each coin into a hill peaking at its centre; local maxima become markers; `cv2.watershed` floods the inverted distance map so touching coins are split at the neck. Each coin's size = the **peak of its hill** (largest inscribed circle). |
| `colour` | Colour check | HoughCircles, then the median colour of the **ring** (0.75–0.9 R) and the **centre** (< 0.45 R) is divided by the paper colour (white balance) and classified silver / gold / copper by HSV saturation and hue. Only coins with that metal signature are candidates; then the nearest size wins, with double tolerance. |

**Discussion.** The baseline is simple and good enough when the scale is exact and coins are apart, but it decides the denomination from one voted radius, so its mean diameter error (0.34 mm) eats a third of the 1 mm margin. Watershed measures the coin from the whole segmented region instead of from edge votes, which makes it five times more precise (0.06 mm) and naturally splits touching coins; its weakness is the foreground mask, which needs a plain background that differs in colour from the coins (silver on white paper is the hard case, handled by using LAB distance instead of brightness). The colour check attacks the problem from a different side: once the metal is known, there are at most two candidate sizes (25/21/19 mm for silver, 23 mm for gold, 18 mm for copper), so a 3% scale error from a tilted phone or a card that is not flat no longer flips 10 pt into 5 pt; it is the only variant that survives that test. I would ship the colour check, and use watershed's inscribed-circle radius instead of the Hough radius if the coins are often in piles.

<a id="05"></a>
### 05 · Bubble-Sheet Exam Grader

Tier 1 · Foundational · [project folder](../projects/bubble_sheet_grader) · [live demo](https://cv237239.vercel.app/p/bubble-sheet-grader)

| Key | Variation | What changes | Result on the synthetic sheets |
|-----|-----------|--------------|--------------------------------|
| `standard` | Standard grading | Steps 1–5: always the fullest bubble | Correct on clean sheets; on the ambiguous sheet it silently picks one bubble for 2 double marks and 1 faint mark |
| `review` | Ambiguity review | Two thresholds: ≥ 0.5 = filled, 0.15–0.5 = faint. 2+ filled → **double**, only faint → **faint**; neither is scored, both are listed and boxed for a human | Flags exactly Q4 (faint), Q8 and Q21 (double) |
| `analytics` | Item analysis | Grades a batch, then per question: **facility** p (share correct), **discrimination** D (p of the top 27% minus p of the bottom 27%), and a question × choice heat-map with the key outlined | On 12 sheets the hardest question and every score match ground truth |

**Discussion.** All three share the same reader; they differ in what they do with uncertainty. Standard grading is what a scanner at a test centre does: fast, but a student who changes an answer without erasing cleanly is graded on whichever bubble happens to have more ink, and nobody knows. Review mode gives up a few automatic points (21/30 instead of 22/30 on the ambiguous sheet) in exchange for never guessing, which is the right trade-off for a final exam where a wrong grade costs an appeal. Analytics turns the grader into a teaching tool: a question with low facility *and* low or negative discrimination (strong students got it wrong as often as weak ones) usually has an ambiguous stem or a wrong key, and the heat-map shows which distractor pulled students away. With only 12 random synthetic students the D values are noisy; a real class of 40+ gives stable numbers. I would run review mode for grading and analytics once per exam.

<a id="06"></a>
### 06 · Court Lines & Top-Down Tactical View

Tier 1 · Foundational · [project folder](../projects/court_view) · [live demo](https://cv237239.vercel.app/p/court-view)

| Key | Variation | What changes | Result on the synthetic photos |
|-----|-----------|--------------|--------------------------------|
| `template` | Template match (baseline) | Steps 1–6 on Canny edges of the whole photo | Corners within 3.4–4.9 px with plain stands; **fails** (corners 466–672 px off) when the stands have white railings and stair aisles |
| `colour` | Colour-segmented lines | Before Hough: find the floor colour (most common hue/saturation in the lower half), keep pixels that are **white** (low saturation, bright) **and next to the floor**. Hough and scoring run on that paint mask | Corners within 2.4 px in both cases; 3× fewer edge pixels, fewer hypotheses (90–315 instead of 441) |
| `heatmap` | Position heat-map | Colour pipeline, then players = blobs on the court that are neither floor nor paint (`connectedComponentsWithStats`); each blob's **lowest point (the feet)** is projected into metres and summed as Gaussians on the diagram. Accepts several frames from a fixed camera | 9–10 of 10 players found per frame, 30 positions from 3 frames |

**Discussion.** The baseline is general: it works for any court colour and needs no tuning, but Hough only keeps the strongest lines, and in a real sports hall the stands, railings, scoreboards and advertising boards produce long straight edges that out-vote the court lines; the template score then happily matches the court model to the seat rows (see the failure image). The colour variant spends one assumption, *court lines are white paint on a uniformly coloured floor*, to throw those edges away before Hough, which made it both more robust and more precise (2.4 px vs 3.4 px, because a paint mask has one centred stripe per line instead of two edges). It would break on a court whose lines are not white or on a multi-sport floor with many line colours, where the baseline's generality wins again. The heat-map variation builds on the colour one and adds a key geometric idea: a homography is only valid for points **on the floor plane**, so the player's feet, not the centre of the blob, must be projected; using the blob centre would push far-away players metres too deep. I would ship the colour variant and add the heat-map for match analysis from a fixed camera.

<a id="07"></a>
### 07 · Smart Parking Occupancy

Tier 2 · Intermediate · [project folder](../projects/parking_occupancy) · [live demo](https://cv237239.vercel.app/p/parking-occupancy)

| Key | Variation | What changes | Synthetic result (sun / hard shadow) |
|-----|-----------|--------------|--------------------------------|
| `edges` | Edge density (baseline) | `GaussianBlur` → `Canny(60,150)`; score = fraction of edge pixels in the bay | 12/12 · 9/12 |
| `mog2` | MOG2 background | `createBackgroundSubtractorMOG2` learns the earlier frames, score = foreground fraction in the last | 12/12 · 10/12 |
| `texture` | Colour variance | Divide the frame by a heavy blur (flattens light), then mean 7×7 local std over B, G, R | 12/12 · 12/12 |

**Discussion.** The edge baseline works because cars are full of edges (windows, lamps, panel gaps) while
asphalt is smooth, but Canny thresholds are absolute: in deep shadow a dark car's edges fall below 60 grey levels
and it disappears. MOG2 does not care what a car looks like, only that the bay differs from what it learnt, which
makes it the most sensitive in stable light, but any lighting change the model has not seen (cloud, building
shadow, headlights at night) shows up as foreground, and a car that stays parked all day is slowly absorbed into
the background. Colour variance divides out the illumination first, so a shadow multiplies both numerator and
denominator and cancels; only the shadow's thin boundary survives. It is the one I would ship for an outdoor
single camera, with MOG2 kept for indoor garages where the light never changes.

<a id="08"></a>
### 08 · Photogrammetric Produce Sizer

Tier 2 · Intermediate · [project folder](../projects/produce_sizer) · [live demo](https://cv237239.vercel.app/p/produce-sizer)

| Key | Variation | What changes | Synthetic result |
|-----|-----------|--------------|------------------|
| `otsu` | Otsu (baseline) | `cv2.threshold(..., THRESH_OTSU)` on the HSV saturation channel, largest blob | ±1.3 mm on a plain table; +15 to +39 mm on a placemat |
| `grabcut` | GrabCut | `cv2.grabCut` seeded from the distance-transform peak of the Otsu mask, then an opening with a disc ⅓ of the fruit radius | ±1.3 mm plain; ±1.5 mm on the placemat |
| `ripeness` | Size + ripeness | Baseline size + circular mean hue of the fruit → ripe / turning / unripe and a 0–100 score | orange → ripe 95, yellow → turning 55, green → unripe 0 |

**Discussion.** Otsu picks the single threshold that best separates two histogram peaks, which is perfect when
the scene really has two classes (grey table, colourful fruit) and fails as soon as the background is also
colourful: every placemat blob touching the fruit is merged in and the length jumps by centimetres. GrabCut fits
separate colour models (Gaussian mixtures) to fruit and background and cuts along strong edges, so it can tell a
green lime from the red and blue blobs next to it; the price is ~10× the runtime and the need for a seed, which
here comes from the Otsu mask's distance transform (its peak is the centre of the *thickest* blob, i.e. the fruit).
The ripeness variation does not change the size at all; it adds a second, independent output from the same
mask. Hue is averaged on the circle (sin/cos) because red sits at both ends of OpenCV's 0–180 hue range. I would
ship GrabCut + the ripeness grade together.

<a id="09"></a>
### 09 · Pilgrim ID & Luggage-Tag Rectifier

Tier 2 · Intermediate · [project folder](../projects/id_rectifier) · [live demo](https://cv237239.vercel.app/p/id-rectifier)

| Key | Variation | What changes | Synthetic result |
|-----|-----------|--------------|------------------|
| `clahe` | CLAHE (baseline) | `cv2.createCLAHE(clipLimit=3, tileGridSize=8×8)` on Lab L only | spread 0.60→0.35, cast unchanged, ink F1 0.21 |
| `retinex` | Retinex | Multi-scale retinex: mean over 3 blur sizes of `log(I) − log(GaussianBlur(I))`, then a 1–99 % stretch | spread →0.08, cast 8.5→2.0, ink F1 **0.99** |
| `grayworld` | Gray-world + gamma | Scale B, G, R to the same mean, then a gamma that puts mean brightness at 0.5 | spread →0.28, cast 8.5→**0.7**, ink F1 0.23 |

**Discussion.** CLAHE equalises the histogram of each tile separately (with a clip limit so noise is not
amplified), which makes text in the shadow much easier for a *person* to read, but the tiles are blended so the
shadow boundary survives and a single global threshold still turns the shadowed half black. Retinex attacks the
model directly: the blur estimates the illumination, and subtracting it in the log domain divides it out, so the
shadow, the glare and most of the colour cast disappear together; the costs are a slightly washed-out look and
halos near very strong edges. Gray-world and gamma are *global*: one gain per channel and one curve for the whole
card, which is the best of the three at neutralising the warm sunlight but by construction cannot touch a shadow
over half the card. For OCR I would ship retinex; for a photo meant for a human, CLAHE looks most natural.

<a id="10"></a>
### 10 · Desert HDR Fusion

Tier 2 · Intermediate · [project folder](../projects/hdr_fusion) · [live demo](https://cv237239.vercel.app/p/hdr-fusion)

| Key | Variation | What changes | Synthetic result (clipped %) |
|-----|-----------|--------------|--------------------|
| `debevec` | Debevec merge (baseline) | Undo the camera gamma (`crf`), `cv2.createMergeDebevec` → float radiance map, `cv2.createTonemapReinhard` → 8-bit | 36.9 → **0.3** |
| `mertens` | Mertens fusion | `cv2.createMergeMertens`: per-pixel weights for contrast, saturation, well-exposedness, blended with Laplacian pyramids; no times, no response curve | 36.9 → 12.0 |
| `single` | Single-shot pseudo-HDR | Middle shot only: split log-luminance into a `cv2.bilateralFilter` base + detail, compress the base 4 : 1, keep the detail | 36.9 → 13.7, but 36.9 % unrecoverable |

**Discussion.** Debevec builds a physically meaningful radiance map (each pixel = a weighted average of
`linear(value) / time` over the shots, ignoring values near 0 and 255), so it needs correct exposure times and
a camera response; it then needs a separate tone-mapping step, and that step decides the look. I use the known
gamma response by default: `"crf": "calibrate"` recovers the response with Debevec & Malik's least squares
instead, but with only three synthetic shots it is poorly constrained and tints the sky green, a nice lesson
in why the original paper used many exposures. Mertens skips physics: it chooses, pixel by pixel, how much to
trust each shot and blends them in a Laplacian pyramid so the seams vanish. It needs no times, is fast and
looks natural, but it keeps the sun's halo bright (most of its 12 %). Single-shot tone mapping makes one photo
*look* HDR by lifting the shadows (the wall gets more than 2× brighter) while compressing the highlights, but the
36.9 % of the sky that was already white stays detail-less. For a phone app I would ship Mertens; for anything
that needs real radiance (e.g. measuring glare), Debevec.

<a id="11"></a>
### 11 · Build-Your-Own ISP

Tier 2 · Intermediate · [project folder](../projects/isp_demo) · [live demo](https://cv237239.vercel.app/p/isp-demo)

| Key | Variation | What changes | Chart result (PSNR · noise, day / low light) |
|-----|-----------|--------------|------------------|
| `bilinear` | Bilinear demosaic (baseline) | Missing colour = weighted average of the nearest same-colour neighbours (normalised convolution) | 18.1 dB · 2.9 / 9.9 |
| `malvar` | Edge-aware demosaic | Malvar–He–Cutler 5×5 filters: bilinear + a correction from the other channels' Laplacian | **22.5 dB** · 3.8 / 12.5 |
| `night` | Night mode | Bilinear, then `cv2.fastNlMeansDenoisingColored` in linear light *before* gamma | 18.2 dB · **1.1 / 1.6** |

**Discussion.** Bilinear interpolation assumes every channel is smooth on its own, so at an edge red and blue are
interpolated from pixels on both sides and you get zipper patterns and false colour on the zone plate and the
"red on blue" text. Malvar's filters add the local curvature of the channel that *is* known (green is sampled twice
as densely), because colour channels change together at edges; that buys 4.4 dB here at the cost of 5×5 instead of
3×3 filters. The same edge-preserving correction also preserves noise, which is why Malvar's flat-patch noise is
slightly higher. Night mode leaves demosaicing alone and attacks noise instead: non-local means averages patches
that look alike anywhere in a 21×21 window, and doing it before the gamma curve matters because gamma stretches the
dark values (where the noise is) the most. It flattens noise six-fold in low light but also softens the finest
zone-plate rings, so PSNR barely moves. A real phone does both: an edge-aware demosaic and a denoise tuned to the ISO.

<a id="12"></a>
### 12 · AR Museum & Campus Guide

Tier 2 · Intermediate · [project folder](../projects/ar_guide) · [live demo](https://cv237239.vercel.app/p/ar-guide)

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

<a id="13"></a>
### 13 · Crop Leaf-Disease Classifier

Tier 3 · Advanced · [project folder](../projects/leaf_disease_classifier) · [live demo](https://cv237239.vercel.app/p/leaf-disease-classifier)

| Key | Variation | What changes | Result |
|-----|-----------|--------------|--------|
| `knn` | Colour/texture kNN (baseline) | Hand-crafted colour + LBP features, distance-weighted kNN | ≥ 85% on procedural leaves; PlantVillage: 55.3% test (1,000 images) |
| `cnn` | MobileNetV2 | Learned features, frozen ImageNet backbone + new head, ONNX | **96.9% test** (best val 96.7%, 5 epochs) on 38 PlantVillage classes |
| `severity` | Lesion severity | No classifier: segments lesions/yellowing and reports % affected + grade | 0% healthy, 2–16% diseased samples |

**Discussion.** The kNN baseline only sees what I told it to measure (colour proportions and texture), so it
separates diseases with distinct colours (yellowing vs. brown blight vs. white mildew) but struggles between
diseases that look alike in colour, such as different bacterial and fungal spot diseases on the same crop. It also
needs no GPU and its mistakes are explainable from the features. The CNN learns shape cues (spot borders, concentric
rings, vein patterns) that the hand-crafted features cannot express, which is why transfer learning usually wins by
a wide margin on PlantVillage. Its weakness is that PlantVillage photos all have the same plain background, so it can
fail on field photos with soil and other leaves behind them. The severity variation answers a different question
("how bad is it?" instead of "what is it?"), and a farmer often needs that to decide whether to spray. Its hue rules
break under strong yellow lighting or on naturally variegated leaves. I would ship the CNN for the diagnosis with
severity next to it, and keep kNN as the fallback that works offline.

<a id="14"></a>
### 14 · Arabic Handwritten Character Classifier

Tier 3 · Advanced · [project folder](../projects/arabic_ocr) · [live demo](https://cv237239.vercel.app/p/arabic-ocr)

| Key | Variation | What changes | Result |
|-----|-----------|--------------|--------|
| `hog_svm` | HOG + SVM (baseline) | Fixed gradient-orientation features + linear SVM | 99.8% held-out on augmented fonts; AHCD: 83.6% test |
| `cnn` | CNN | Learned convolutional features, trained on AHCD handwriting | **94.5% test** on AHCD (3,360 letters, 15 epochs) |
| `word` | Word reader | Adds segmentation + right-to-left ordering in front of the classifier | Reads the sample word كتب (3/3 letters) |

**Discussion.** HOG + SVM is fast, tiny (~50 KB) and easy to reason about: you can draw the HOG cells and see what
it compares. But its 8×8 cells are coarse, so letters that differ by a small loop or a dot position (ع/غ, ف/ق,
ح/خ) land in almost the same descriptor. The CNN learns finer, position-tolerant features and is usually 10–15
points better on AHCD. The cost is training on a GPU and a model that is harder to explain. The word reader is the
variation closest to a real product, and most of its errors come from **segmentation** rather than
classification: joined handwriting has ligatures where the "thin joint" rule cuts in the wrong place, and letters
such as س can be split into several pieces. It works well for letters written separately (as children do in the
Hijja dataset) and is a starting point for connected script. I would ship the CNN as the classifier behind the word
reader.

<a id="15"></a>
### 15 · Deepfake Face-Frame Detector

Tier 3 · Advanced · [project folder](../projects/deepfake_detector) · [live demo](https://cv237239.vercel.app/p/deepfake-detector)

| Key | Variation | What changes | Result |
|-----|-----------|--------------|--------|
| `fft` | Frequency baseline | 32-number azimuthal spectrum + logistic regression; no deep model | AUC 0.974 on synthetic proxy frames; 140k faces: AUC 0.45 (no signal) |
| `cnn` | CNN | Transfer-learned EfficientNet-B0 on the face crop, exported to ONNX | **99.8% test accuracy, AUC 1.000** on the 140k-faces test split |
| `occlusion` | Evidence map | Same decision, plus where it comes from: grey-patch occlusion, scored by the CNN if present, else by the FFT model | Correctly lights up the region a scorer depends on (unit test) |

**Discussion.** The FFT baseline is tiny, explainable and fast (one FFT per frame), and it looks at exactly the
artefact we can name: energy in the high-frequency tail. Its weakness is that the same tail is changed by things that
have nothing to do with manipulation: heavy JPEG, motion blur or a resized upload can make a real frame look "too
smooth", so it is brittle across sources. The CNN learns its own features from 100k faces and is expected to win clearly
on the same distribution, but it is a black box and can latch onto dataset quirks (for example FFHQ's alignment)
rather than manipulation. The occlusion variant does not change the decision; it makes either model auditable, which
is what a newsroom or a moderator actually needs: it shows whether the score came from the face itself or from a
corner of the background. I would ship the CNN with the occlusion map on, and keep the FFT score as a cheap second
opinion that flags frames where the two disagree.

<a id="16"></a>
### 16 · Cairo Junction Vehicle Counter

Tier 3 · Advanced · [project folder](../projects/vehicle_counter) · [live demo](https://cv237239.vercel.app/p/vehicle-counter)

| Key | Variation | What changes | Result on the synthetic junction |
|-----|-----------|--------------|--------------------------------|
| `mog2` | MOG2 + size rule (baseline) | Class from blob area only | 5/5 correct; crossings exact |
| `cnn` | CNN classifier | Each blob crop is labelled by a MobileNetV3 trained on public MIO-TCD traffic-camera crops (motorbike / car / van / bus-truck / other; "other" blobs are not counted) | **92.9% best validation accuracy** on 2,097 held-out MIO-TCD crops (5 classes, 12 epochs); on the drawn synthetic junction it rejects 4 of 5 cartoon vehicles as "other" (1/5 counted) |
| `speed` | Speed estimate | Matches blobs between frames, converts displacement to km/h with a calibrated scale | Mean 56.6 km/h vs 56.7 true; max 72.0 vs 72.0 |

**Discussion.** The size rule needs no training and is right whenever vehicle size is what separates the classes,
which holds for a fixed overhead camera. It breaks in exactly the Cairo cases that matter: a microbus and a large
SUV have the same footprint, two motorbikes riding side by side merge into one "car", and anything far from the
camera looks small. The CNN looks at appearance (windows, shape, colour) instead of area, so it can separate
a van or microbus from a car, and its extra "other" class throws away blobs that are not motor vehicles
(pedestrians, bicycles, shadows that survived the mask), which the size rule would count as motorbikes. It is
trained on MIO-TCD, 50,000 crops from North American traffic cameras, so it has never seen a Cairo microbus or a
tuk-tuk: "van" is the closest class, and a tuk-tuk will most likely come out as motorbike or car. Fine-tuning on a few
hundred crops from the target camera (`train.py crops`) would fix that. It also
still inherits MOG2's segmentation errors: if two vehicles are one blob, the crop is wrong before the CNN sees it.
The speed variant reuses the same tracking and adds the one thing a count cannot give: whether traffic is
flowing. Its accuracy depends entirely on calibration. One metres-per-pixel number is only valid for a top-down
view; for an angled camera the next step is a homography from four road points with known distances
(`cv2.getPerspectiveTransform`) before measuring. For a real deployment I would ship MOG2 + CNN for counting and
turn speed on only for cameras that have been calibrated.

<a id="17"></a>
### 17 · Crowd Density Estimator

Tier 3 · Advanced · [project folder](../projects/crowd_density) · [live demo](https://cv237239.vercel.app/p/crowd-density)

| Key | Variation | What changes | Result (synthetic MAE) |
|-----|-----------|--------------|------------------------|
| `texture` | Texture density (baseline) | Canny edge pixels per cell × one calibrated constant | 4.6 people / image; ShanghaiTech B: MAE 75.2 (refit on Part B train) |
| `blobs` | Head-blob counting | Multi-scale LoG finds each head; one blob = one person | 1.6 people / image; ShanghaiTech B: MAE 776.9 (LoG fires on texture in real photos) |
| `cnn` | CNN density map | MobileNetV2 density regression; count = sum of the map | **ShanghaiTech B: MAE 12.0**, RMSE 19.7 (316 test images) |

**Discussion.** Texture is the most robust to *what* people look like, since it never looks for a person, but it
measures "busyness", not people: a patterned carpet, trees or a banner count as crowd, and in a very dense crowd
the edges saturate so it under-counts. It also needs recalibrating for every camera height. Head blobs are
interpretable (you can see every detection) and were the most accurate on the synthetic plaza, where heads are
clean dark discs. On real photos they fail in two opposite ways: in sparse scenes dark bags and shadows become
"heads", and in packed crowds the heads touch, so the LoG merges them, which is why the blob variant is expected
to lose to the CNN on ShanghaiTech. The CNN learns from 400 annotated photos what a head looks like at many
sizes and in partial occlusion, and regressing density instead of detecting removes the "touching heads"
problem, but it is the only variant that needs a GPU to train and it inherits the dataset's camera heights. I
would ship the CNN for counts and keep the zone logic, which is the part that turns a number into a safety
decision, the same for all three.

<a id="18"></a>
### 18 · Medical Image Screening Classifier

Tier 3 · Advanced · [project folder](../projects/medical_screening) · [live demo](https://cv237239.vercel.app/p/medical-screening)

| Key | Variation | What changes | Result on the test split |
|-----|-----------|--------------|--------------------------|
| `cnn` | CNN (baseline) | Plain cross-entropy, threshold 0.5 | Recall 0.995, precision 0.768, specificity 0.50, AUC 0.948 |
| `weighted` | Class-weighted | Balanced loss + threshold tuned for ≥ 95% recall on validation | Recall 0.979, precision 0.830, specificity 0.67, AUC 0.952 (threshold 0.595) |
| `occlusion` | Occlusion map | Same model, plus a sensitivity map of where it looks | Not measured quantitatively; on procedural X-rays the hottest cell lands on the drawn consolidation (see tests) |

**Discussion.** The plain CNN looks good on accuracy, but much of that comes from the imbalance: it rarely says
"normal", so specificity is low and many healthy patients would be recalled. The class-weighted model with a
recall-targeted threshold makes the trade-off explicit: we choose the operating point (≥ 95% recall) and then report
the precision we pay for it, which is how a screening test is evaluated in practice. Its threshold comes from
validation, never from the test set. The occlusion map changes no prediction, but it is the variation that builds
(or destroys) trust: it is the quickest way to catch a model that has learned hospital-specific markers instead of
lung opacity. It costs 65 forward passes per image. I would ship the weighted model with the occlusion map
shown next to every positive result.
