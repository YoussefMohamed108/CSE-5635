# Smart Parking Occupancy

> CSE381/CSE5635 Computer Vision portfolio · catalog #07 · Tier 2 · Intermediate
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/parking-occupancy)** · Deployment: https://cv237239.vercel.app/

Reports which marked parking bays are occupied from one fixed camera, so a campus car park can show
"14 free" at the gate without a sensor in every bay.

| Edge density (baseline) | Colour variance, hard shadow | MOG2 foreground |
|---|---|---|
| ![edges](../../web/public/samples/parking-occupancy/edges.jpg) | ![texture](../../web/public/samples/parking-occupancy/texture_shadow.jpg) | ![mog2](../../web/public/samples/parking-occupancy/mog2_mask.jpg) |

## Result
On the bundled synthetic frames (12 bays, 6 occupied): **12/12 bays correct for all three variations in sun**;
with a building's hard shadow over the left half: edges **9/12**, MOG2 **10/12**, colour variance **12/12**.
_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/parking-occupancy)._

## How it works (study guide)
The camera never moves, so the bays are drawn **once** and every frame is just "look inside each polygon".

1. **Bay layout** — `samples/bays.json` stores each bay as a polygon in normalised (0–1) coordinates, so it
   still fits if the frame is resized. `bay_masks()` rasterises each polygon with `cv2.fillPoly` after shrinking
   it 12 % towards its centre, so the white painted lines never count as "something in the bay".
2. **One number per bay** (this is what the variations change, see below).
3. **Threshold** — score above the variant's threshold → occupied (red), else free (green).
4. **Temporal smoothing** — when several frames are uploaded, every frame is classified and each bay takes a
   majority vote (`smooth_decisions`). A person walking through one frame no longer flips the bay.
5. **Overlay** — polygons filled with `cv2.fillPoly` and blended with `cv2.addWeighted`; the bay's score is
   printed under its number so you can see how close each decision was.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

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

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/parking_occupancy/requirements.txt
python -m projects.parking_occupancy.main projects/parking_occupancy/samples/lot_shadow.jpg --variant texture
# MOG2: first frame = empty lot (background), last frame = the one to classify
python -m projects.parking_occupancy.main projects/parking_occupancy/samples/lot_empty.jpg projects/parking_occupancy/samples/lot_busy.jpg --variant mog2
```
Outputs go to `outputs/parking_occupancy/`. Tests: `pytest projects/parking_occupancy`.
Regenerate the synthetic frames with `python -m projects.parking_occupancy.samples.make_sample`.
For a new camera, edit `samples/bays.json` (one polygon per bay, x and y divided by the frame width and height).

## What I learned
Shadows are the main enemy of a classical occupancy detector, because they change exactly the edges and intensities the detector relies on. Dividing out the illumination before measuring colour variance was a small change that fixed the shadow case completely.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
