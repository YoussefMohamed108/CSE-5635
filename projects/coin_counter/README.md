# Egyptian Coin Counter

> CSE381/CSE5635 Computer Vision portfolio · catalog #04 · Tier 1 · Foundational
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/coin-counter)**

Counts scattered Egyptian coins from one overhead photo, sorts them by denomination and totals their value.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Total-value accuracy over your test photos (e.g. 18/20 exact)._

## How it works
Gaussian blur → HoughCircles → radius binning calibrated on an in-frame reference → total value

**Input:** one overhead photo of coins on a plain background with a reference object
**Data:** Self-captured coin photos, varied counts and arrangements

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `hough` | HoughCircles (baseline) | Radius binning against a reference | _TODO_ |
| `watershed` | Watershed | Distance transform + watershed separates touching coins | _TODO_ |
| `colour` | Colour check | Adds a hue/saturation test for similar-sized coins | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/coin_counter/requirements.txt
python -m projects.coin_counter.main projects/coin_counter/samples/example.jpg --variant hough
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
