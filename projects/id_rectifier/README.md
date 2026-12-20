# Pilgrim ID & Luggage-Tag Rectifier

> CSE381/CSE5635 Computer Vision portfolio · catalog #09 · Tier 2 · Intermediate
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/id-rectifier)** · Deployment: https://cv237239.vercel.app/

Rectifies ID cards and luggage tags shot in harsh sun and shadow (think of a group leader photographing tags
outdoors) so that their text becomes readable by a person or by OCR.

| Input (angle, shadow, warm cast, glare) | CLAHE (baseline) | Retinex | Gray-world + gamma |
|---|---|---|---|
| ![input](../../web/public/samples/id-rectifier/input.jpg) | ![clahe](../../web/public/samples/id-rectifier/clahe.jpg) | ![retinex](../../web/public/samples/id-rectifier/retinex.jpg) | ![grayworld](../../web/public/samples/id-rectifier/grayworld.jpg) |

## Result
On the synthetic card (diagonal shadow at 30 % light, warm cast, glare): **ink F1 after a global Otsu threshold
goes from 0.21 (raw) to 0.99 with retinex**; CLAHE and gray-world leave it at 0.21–0.23 because they cannot
remove a shadow that covers only part of the card. Illumination spread 0.60 → 0.35 (CLAHE), 0.08 (retinex), 0.28 (gray-world).
_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/id-rectifier)._

## How it works (study guide)
1. **Find the card** — reused from the Document Scanner project (`find_page_corners`): blur, `cv2.Canny`,
   largest contour that `cv2.approxPolyDP` reduces to 4 convex corners.
2. **Make it flat** — `cv2.getPerspectiveTransform` + `cv2.warpPerspective` (`warp_to_rect`), rotated to landscape.
   After this step every card looks front-on, whatever the angle of the photo.
3. **Fix the light** — this is the part each variation does differently (below).
4. **Check** — two numbers that need no ground truth: *illumination spread* (std/mean of a very blurred
   lightness map; 0 = perfectly even light) and *colour cast* (how far the average colour is from grey in Lab's
   a/b plane). The last output image shows what a simple OCR engine would see after a global Otsu threshold.

The model behind all three: **observed image = reflectance (the ink and card) × illumination (sun, shadow)**.
A good correction keeps the first factor and throws away the second.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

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

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/id_rectifier/requirements.txt
python -m projects.id_rectifier.main projects/id_rectifier/samples/pilgrim_id_harsh_sun.jpg --variant retinex
```
Outputs go to `outputs/id_rectifier/`. Tests: `pytest projects/id_rectifier`.
Regenerate the synthetic photo with `python -m projects.id_rectifier.samples.make_sample`
(the card is fictional sample data).

## What I learned
Local problems such as a shadow over half the card cannot be fixed by global corrections, however well tuned. Retinex worked because it models the shadow as illumination and divides it out, which raised the ink F1 from 0.21 to 0.99.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
