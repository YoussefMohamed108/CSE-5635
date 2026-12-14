# Crowd Density Estimator

> CSE381/CSE5635 Computer Vision portfolio · catalog #17 · Tier 3 · Advanced
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/crowd-density)**

Estimates crowd density from an elevated view and flags safe / caution / overcrowded zones.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Mean absolute count error on ShanghaiTech test images._

## How it works
edge/texture density baseline → blob counting → lightweight CNN density regression → heat-map + thresholds

**Input:** one elevated-view crowd photo
**Data:** ShanghaiTech (or any public crowd dataset)

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `texture` | Texture density (baseline) | Edge/texture density per cell | _TODO_ |
| `blobs` | Head-blob counting | LoG blob detection | _TODO_ |
| `cnn` | CNN density map | Lightweight density regression | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/crowd_density/requirements.txt
python -m projects.crowd_density.main projects/crowd_density/samples/example.jpg --variant texture
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
