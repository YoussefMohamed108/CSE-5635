# Build-Your-Own ISP

> CSE381/CSE5635 Computer Vision portfolio · catalog #11 · Tier 2 · Intermediate
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/isp-demo)** · Deployment: https://cv237239.vercel.app/

An interactive camera image signal processor: upload any photo, it is turned into a simulated sensor RAW, and
you watch black level, demosaicing, white balance and gamma rebuild it stage by stage.

| 1 Raw Bayer mosaic | 2 Demosaiced (linear) | 4 Final (Malvar) | Night mode, low light |
|---|---|---|---|
| ![raw](../../web/public/samples/isp-demo/raw.jpg) | ![demosaic](../../web/public/samples/isp-demo/demosaiced.jpg) | ![final](../../web/public/samples/isp-demo/malvar.jpg) | ![night](../../web/public/samples/isp-demo/night_low.jpg) |

## Result
On the bundled test chart: **PSNR vs the original 18.1 dB (bilinear) → 22.5 dB (Malvar)**. In low light, night
mode cuts the noise in a flat grey patch from **9.9 to 1.6** grey levels (std).
_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/isp-demo)._

## How it works (study guide)
A sensor photosite only counts light; a colour filter array (**Bayer RGGB**: half green, a quarter each red and blue)
makes each one see one colour. The ISP turns those numbers into a picture:

0. **Simulate the RAW** (`simulate_raw`) — the uploaded photo is the ground truth. Undo sRGB gamma (back to linear
   light), multiply by a colour cast (sensor + illuminant), keep one colour per pixel in the RGGB pattern, scale to
   10 bits, add a black level of 64 and noise (shot noise ∝ √signal + read noise). A grey upload is treated as a
   real mosaic instead.
1. **Black level** — `(raw − 64) / (1023 − 64)`: a sensor never outputs 0 in the dark; the pedestal must go before any
   multiplication, otherwise white balance would tint the shadows.
2. **Demosaic** — fill in the two missing colours at every pixel (the variations below). Uses `cv2.filter2D`.
3. **White balance, gray-world** — assume the scene averages to grey: gains = mean(G) / mean(channel). It recovered
   B 1.75 and R 1.19 for a true 1.67 and 1.33; the chart is not exactly grey on average, which is gray-world's weakness.
4. **Gamma** — the sRGB curve (`linear_to_srgb`), because displays and eyes are not linear: without it the image
   looks dark and harsh (compare stage 3 and 4).
5. **Tone curve** — a gentle S-curve for contrast.

The site shows every stage, so you can see exactly what each step contributes.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website; the **Light** option
switches to a low-light capture (1/8 of the light, 8× digital gain).

| Key | Variation | What changes | Chart result (PSNR · noise, day / low light) |
|-----|-----------|--------------|------------------|
| `bilinear` | Bilinear demosaic (baseline) | Missing colour = weighted average of the nearest same-colour neighbours (normalised convolution) | 18.1 dB · 2.9 / 9.9 |
| `malvar` | Edge-aware demosaic | Malvar–He–Cutler 5×5 filters: bilinear + a correction from the other channels' Laplacian | **22.5 dB** · 3.8 / 12.5 |
| `night` | Night mode | Bilinear, then `cv2.fastNlMeansDenoisingColored` in linear light *before* gamma | 18.2 dB · **1.1 / 1.6** |

**Discussion.** Bilinear interpolation assumes every channel is smooth on its own, so at an edge red and blue are
interpolated from pixels on both sides and you get zipper patterns and false colour on the zone plate and the
"red on blue" text. Malvar's filters add the local curvature of the channel that *is* known (green is sampled twice
as densely), because colour channels change together at edges; that buys 4.4 dB here at the cost of 5×5 instead of
3×3 filters. The same edge-preserving correction also preserves noise, which is why Malvar's flat-patch noise is
slightly higher. Night mode leaves demosaicing alone and attacks noise instead: non-local means averages patches
that look alike anywhere in a 21×21 window, and doing it before the gamma curve matters because gamma stretches the
dark values (where the noise is) the most. It flattens noise six-fold in low light but also softens the finest
zone-plate rings, so PSNR barely moves. A real phone does both: an edge-aware demosaic and a denoise tuned to the ISO.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/isp_demo/requirements.txt
python -m projects.isp_demo.main projects/isp_demo/samples/test_chart.png --variant malvar
python -m projects.isp_demo.main projects/isp_demo/samples/test_chart.png --variant night --light low
```
Outputs (one image per stage) go to `outputs/isp_demo/`. Tests: `pytest projects/isp_demo`.
Regenerate the chart with `python -m projects.isp_demo.samples.make_sample`.

## What I learned
Building each stage of the pipeline by hand showed me how much of a photo's look comes from processing rather than from the sensor. Demosaicing and denoising pull against each other, since edge-aware interpolation also preserves noise, and the order of the stages (denoise before gamma) matters.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
