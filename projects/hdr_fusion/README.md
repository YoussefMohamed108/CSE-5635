# Desert HDR Fusion

> CSE381/CSE5635 Computer Vision portfolio · project 07 · catalog #10 · Tier 2 · Intermediate
> **Status: planned** · [Live demo](https://cse-5635.vercel.app/p/hdr-fusion)

Merges an exposure bracket so harsh sun and deep shadow keep detail in one image.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Clipped-pixel % before vs after (e.g. 23% → 1.8%)._

## How it works
align → linearise (undo gamma) → weighted merge → tone-map to 8-bit

**Input:** a 3–5 shot exposure bracket of one scene
**Data:** Self-captured exposure brackets of high-contrast outdoor scenes
**Stretch goal:** Simple ghost removal for slight motion

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/hdr_fusion/requirements.txt
python -m projects.hdr_fusion.main projects/hdr_fusion/samples/1.jpg projects/hdr_fusion/samples/2.jpg projects/hdr_fusion/samples/3.jpg
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
