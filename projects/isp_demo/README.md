# Build-Your-Own ISP

> CSE381/CSE5635 Computer Vision portfolio · catalog #11 · Tier 2 · Intermediate
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/isp-demo)**

Interactive camera image-signal-processor: watch black level, demosaic, white balance and gamma applied stage by stage.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: PSNR of your output vs the phone JPEG for the same shot._

## How it works
black level → demosaic → white balance (gray-world) → gamma → (optional) tone curve; slider picks the stage

**Input:** a RAW-like or simulated Bayer image (samples bundled)
**Data:** A handful of RAW / simulated-Bayer samples bundled with the repo

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `bilinear` | Bilinear demosaic (baseline) | Simple interpolation | _TODO_ |
| `malvar` | Edge-aware demosaic | Malvar–He–Cutler gradient-corrected filters | _TODO_ |
| `night` | Night mode | Adds denoising before gamma | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/isp_demo/requirements.txt
python -m projects.isp_demo.main projects/isp_demo/samples/example.jpg --variant bilinear
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
