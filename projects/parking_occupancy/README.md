# Smart Parking Occupancy

> CSE381/CSE5635 Computer Vision portfolio · project 09 · catalog #7 · Tier 2 · Intermediate
> **Status: planned** · [Live demo](https://cse-5635.vercel.app/p/parking-occupancy)

Reports which marked parking bays are occupied from one fixed camera.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Per-bay accuracy vs hand labels (e.g. 96%)._

## How it works
bay ROIs (once) → edge density / MOG2 per bay → occupied/free → temporal smoothing (video)

**Input:** one frame from the fixed car-park camera (bay layout in samples/)
**Data:** A fixed-camera clip of a campus car park, or a public parking dataset (e.g. PKLot)
**Stretch goal:** Occupancy-rate chart over a day

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/parking_occupancy/requirements.txt
python -m projects.parking_occupancy.main projects/parking_occupancy/samples/example.jpg
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
