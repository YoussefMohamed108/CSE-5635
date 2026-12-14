# Smart Parking Occupancy

> CSE381/CSE5635 Computer Vision portfolio · catalog #07 · Tier 2 · Intermediate
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/parking-occupancy)**

Reports which marked parking bays are occupied from one fixed camera.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Per-bay accuracy vs hand labels (e.g. 96%)._

## How it works
bay ROIs (once) → edge density / MOG2 per bay → occupied/free → temporal smoothing (video)

**Input:** one frame from the fixed car-park camera (bay layout in samples/)
**Data:** A fixed-camera clip of a campus car park, or a public parking dataset (e.g. PKLot)

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `edges` | Edge density (baseline) | Canny edge density per bay | _TODO_ |
| `mog2` | MOG2 background | Background model per bay over frames | _TODO_ |
| `texture` | Colour variance | Local colour variance per bay; robust to shadows | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/parking_occupancy/requirements.txt
python -m projects.parking_occupancy.main projects/parking_occupancy/samples/example.jpg --variant edges
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
