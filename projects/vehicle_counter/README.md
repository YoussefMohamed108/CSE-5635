# Cairo Junction Vehicle Counter

> CSE381/CSE5635 Computer Vision portfolio · catalog #16 · Tier 3 · Advanced
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/vehicle-counter)**

Detects, counts and classifies vehicles at a junction from one fixed camera.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Count error vs hand count per clip, classifier accuracy._

## How it works
MOG2 background subtraction + morphology → blob detection → CNN crop classifier → line-crossing counter

**Input:** 1–3 consecutive frames from a fixed junction camera (full video via CLI)
**Data:** Self-captured or public traffic footage; a few hundred labelled crops

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `mog2` | MOG2 + size rule (baseline) | Class by blob size | _TODO_ |
| `cnn` | CNN classifier | Classifies each blob crop | _TODO_ |
| `speed` | Speed estimate | Displacement between frames with calibrated scale | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/vehicle_counter/requirements.txt
python -m projects.vehicle_counter.main projects/vehicle_counter/samples/1.jpg projects/vehicle_counter/samples/2.jpg projects/vehicle_counter/samples/3.jpg --variant mog2
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
