# Egyptian Coin Counter

> CSE381/CSE5635 Computer Vision portfolio · catalog #04 · Tier 1 · Foundational
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/coin-counter)**

Counts scattered Egyptian coins in one overhead photo, sorts them by denomination and totals their value.
Put a **50 mm square card** (any saturated colour) in the photo so the scale is known; without one the
largest coin is assumed to be a 1 EGP.

| HoughCircles (baseline) | Watershed (touching coins) | Watershed regions | Colour check |
|---|---|---|---|
| ![hough](../../web/public/samples/coin-counter/hough.jpg) | ![ws](../../web/public/samples/coin-counter/watershed.jpg) | ![regions](../../web/public/samples/coin-counter/watershed-regions.jpg) | ![colour](../../web/public/samples/coin-counter/colour.jpg) |

## Coins it knows (2007+ series)
| Coin | Diameter | Metal |
|------|----------|-------|
| 1 EGP | 25 mm | bimetallic: silver ring, gold centre |
| 50 pt | 23 mm | brass-plated steel (gold) |
| 25 pt | 21 mm | nickel-plated steel (silver) |
| 10 pt | 19 mm | nickel-plated steel (silver) |
| 5 pt | 18 mm | copper-plated steel (copper) |

Neighbouring sizes differ by only 1–2 mm, which is 8–16 px at a typical 8 px/mm. That is the whole difficulty.

## Result
On 10 synthetic photos per condition (`samples/make_sample.py`, 10 coins each, total 4.75 EGP):

| Condition | `hough` | `watershed` | `colour` |
|-----------|---------|-------------|----------|
| Scattered coins: exact total | 10/10 | 10/10 | 10/10 |
| Touching coins: exact total | 9/10 | 9/10 | 10/10 |
| Scale 3% off (`--card-mm 48.5`): exact total | 0/10 | 0/10 | **10/10** |
| Mean / max diameter error | 0.34 / 0.57 mm | **0.06 / 0.25 mm** | as hough |

_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/coin-counter)._

## How it works (study guide)
Code: [`core.py`](core.py).

| # | Step | OpenCV call | Why |
|---|------|-------------|-----|
| 1 | Find the reference card | `cvtColor(HSV)`, Otsu on saturation, `findContours`, `approxPolyDP` → 4 corners, square aspect | A coloured card stands out from white paper by **saturation**; its side length in pixels ÷ 50 mm = **px per mm**, so the camera height does not matter. |
| 2 | Blur | `cv2.GaussianBlur(11×11)` | Removes embossing and noise so only the coin outline is a strong edge. |
| 3 | Circles | `cv2.HoughCircles(HOUGH_GRADIENT_ALT)` | Edge pixels vote for centres along their gradient. The radius range comes from the smallest/largest coin at this scale. The ALT method estimates radii more precisely than the classic one, which matters at 1 mm differences. |
| 4 | Sanity filters | foreground fraction, nested-circle check | A real coin's disc differs from the paper; the 1 EGP's centre insert is also a circle, so circles inside a bigger one are dropped. |
| 5 | Radius binning | `d_mm = 2r / px_per_mm` → nearest size within 1.2 mm | Else "unknown" (a button, a foreign coin). |
| 6 | Total | sum of values | Drawn on the photo with per-coin labels. |

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes |
|-----|-----------|--------------|
| `hough` | HoughCircles (baseline) | Steps 1–6 |
| `watershed` | Watershed | Foreground = LAB colour distance from the paper (Otsu), holes filled. `cv2.distanceTransform` turns each coin into a hill peaking at its centre; local maxima become markers; `cv2.watershed` floods the inverted distance map so touching coins are split at the neck. Each coin's size = the **peak of its hill** (largest inscribed circle). |
| `colour` | Colour check | HoughCircles, then the median colour of the **ring** (0.75–0.9 R) and the **centre** (< 0.45 R) is divided by the paper colour (white balance) and classified silver / gold / copper by HSV saturation and hue. Only coins with that metal signature are candidates; then the nearest size wins, with double tolerance. |

**Discussion.** The baseline is simple and good enough when the scale is exact and coins are apart, but it decides the denomination from one voted radius, so its mean diameter error (0.34 mm) eats a third of the 1 mm margin. Watershed measures the coin from the whole segmented region instead of from edge votes, which makes it five times more precise (0.06 mm) and naturally splits touching coins; its weakness is the foreground mask, which needs a plain background that differs in colour from the coins (silver on white paper is the hard case, handled by using LAB distance instead of brightness). The colour check attacks the problem from a different side: once the metal is known, there are at most two candidate sizes (25/21/19 mm for silver, 23 mm for gold, 18 mm for copper), so a 3% scale error from a tilted phone or a card that is not flat no longer flips 10 pt into 5 pt; it is the only variant that survives that test. I would ship the colour check, and use watershed's inscribed-circle radius instead of the Hough radius if the coins are often in piles.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/coin_counter/requirements.txt
python -m projects.coin_counter.main projects/coin_counter/samples/coins_touching.jpg --variant watershed
```
Outputs go to `outputs/coin_counter/`. Regenerate the synthetic photos with
`python -m projects.coin_counter.samples.make_sample`; run the tests with `pytest projects/coin_counter`.

## What I learned
With only 1–2 mm between neighbouring Egyptian coins, measurement precision decides the whole project, so sizing coins from the full watershed region beat sizing them from Hough votes. Adding colour as a second cue made the counter survive a scale error that broke both size-only methods, which convinced me to combine independent cues whenever I can.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
