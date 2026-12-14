# Build-Your-Own ISP

> CSE381/CSE5635 Computer Vision portfolio · project 06 · catalog #11 · Tier 2 · Intermediate
> **Status: planned** · [Live demo](https://cse-5635.vercel.app/p/isp-demo)

Interactive camera image-signal-processor: watch black level, demosaic, white balance and gamma applied stage by stage.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: PSNR of your output vs the phone JPEG for the same shot._

## How it works
black level → demosaic → white balance (gray-world) → gamma → (optional) tone curve; slider picks the stage

**Input:** a RAW-like or simulated Bayer image (samples bundled)
**Data:** A handful of RAW / simulated-Bayer samples bundled with the repo
**Stretch goal:** Side-by-side comparison with the phone's own JPEG

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/isp_demo/requirements.txt
python -m projects.isp_demo.main projects/isp_demo/samples/example.jpg
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
