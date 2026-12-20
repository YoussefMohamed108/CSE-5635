# Photogrammetric Produce Sizer

> CSE381/CSE5635 Computer Vision portfolio · catalog #08 · Tier 2 · Intermediate
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/produce-sizer)** · Deployment: https://cv237239.vercel.app/

Measures the real size of fruit or produce from one phone photo, using a bank card lying next to it as the
ruler, so a market stall or farm can grade produce by size without callipers.

| Otsu (baseline), plain table | Otsu on a cluttered placemat | GrabCut on the same placemat |
|---|---|---|
| ![otsu](../../web/public/samples/produce-sizer/otsu.jpg) | ![otsu clutter](../../web/public/samples/produce-sizer/otsu_clutter.jpg) | ![grabcut](../../web/public/samples/produce-sizer/grabcut_clutter.jpg) |

## Result
Synthetic orange of true size **72 × 64 mm**, photographed at an angle: measured **71.7 × 65.3 mm** (error ≤ 1.3 mm).
On a colourful placemat Otsu is off by 15–39 mm, GrabCut stays within 1.5 mm on all 4 test scenes.
_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/produce-sizer)._

## How it works (study guide)
1. **Find the ruler.** A bank/ID card is always 85.6 × 53.98 mm (ISO 7810 ID-1). In HSV it is the brightest thing
   with almost no saturation: threshold `V > p99 − 35` and `S < 50`, close small gaps (`cv2.morphologyEx`),
   take the biggest contour, `cv2.convexHull` + `cv2.approxPolyDP` → 4 corners, ordered TL, TR, BR, BL
   (`order_corners`, reused from the Document Scanner project).
2. **Photo → millimetres.** `cv2.getPerspectiveTransform(card corners → [0,0],[85.6,0],[85.6,54],[0,54])` gives a
   homography *H*. Because the fruit lies on the same table plane, *H* maps any point on that plane to real
   millimetres, and it undoes the phone's tilt at the same time. This is why one card replaces a full camera
   calibration for a flat scene.
3. **Segment the produce** (this is what the variations change, see below). The card region is masked out first.
4. **Measure in mm.** The fruit outline (`cv2.findContours`) is mapped through *H* with
   `cv2.perspectiveTransform`, then measured on the plane: `cv2.minAreaRect` gives length × width,
   `cv2.contourArea` gives area and the equivalent diameter √(4A/π).

**Limitation to know for the viva:** the outline of a round fruit is slightly *above* the table, so a strongly
tilted photo overestimates the size a little; shoot from roughly above.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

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

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/produce_sizer/requirements.txt
python -m projects.produce_sizer.main projects/produce_sizer/samples/orange.jpg --variant ripeness
python -m projects.produce_sizer.main projects/produce_sizer/samples/lime_on_placemat.jpg --variant grabcut
```
Outputs go to `outputs/produce_sizer/`. Tests: `pytest projects/produce_sizer`.
Regenerate the synthetic photos with `python -m projects.produce_sizer.samples.make_sample`.

## What I learned
Measuring in millimetres needs a reference object and a clean mask, and the mask is where Otsu breaks down as soon as the background is colourful. Seeding GrabCut from the Otsu mask's distance transform gave the accuracy of a smarter segmenter without asking the user to click anything.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
