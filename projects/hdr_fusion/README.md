# Desert HDR Fusion

> CSE381/CSE5635 Computer Vision portfolio · catalog #10 · Tier 2 · Intermediate
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/hdr-fusion)** · Deployment: https://cv237239.vercel.app/

Merges an exposure bracket so that harsh desert sun and deep shadow both keep their detail in one image.

| Middle exposure (input) | Debevec (baseline) | Mertens fusion | Single-shot pseudo-HDR |
|---|---|---|---|
| ![input](../../web/public/samples/hdr-fusion/input.jpg) | ![debevec](../../web/public/samples/hdr-fusion/debevec.jpg) | ![mertens](../../web/public/samples/hdr-fusion/mertens.jpg) | ![single](../../web/public/samples/hdr-fusion/single.jpg) |

## Result
Synthetic 3-shot bracket (1/16, 1/4, 1 relative shutter, 3 px hand shake): **clipped pixels 36.9 % in the middle
exposure → 0.3 % with Debevec**, 12.0 % with Mertens (the sun's halo), 13.7 % single-shot.
Exposure ratios estimated from the pixels alone: 0.249 / 1 / 4.07 (truth 0.25 / 1 / 4).
_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/hdr-fusion)._

## How it works (study guide)
A desert scene spans ~10,000 : 1 between sky and shadowed wall; one 8-bit photo holds maybe 300 : 1. Each
exposure of a bracket records a different slice of that range; HDR keeps each pixel from the shot that exposed it best.

1. **Sort** the uploads darkest → brightest (mean grey), so the order of uploading does not matter.
2. **Align** hand shake: `cv2.phaseCorrelate` on the gradient of log-brightness finds each shot's shift from the
   middle one (edges are in the same place in every exposure, even if the brightness is not); `cv2.warpAffine`
   undoes it and the borders are cropped. *Why not `cv2.createAlignMTB`?* MTB thresholds at each image's median,
   and the bright shot is > 50 % white, so its median is 255: MTB reported a 63 px shift instead of 3.
3. **Exposure times** — uploads lose their EXIF, so `estimate_times` recovers them: linear light is proportional to
   shutter time, so for pixels well exposed in two neighbouring shots, `median(lin_bright / lin_dark)` is the ratio.
4. **Merge / fuse / tone-map** — the three variations below.
5. **Measure** — *clipped %* = pixels with a channel ≥ 250 or all channels ≤ 5. *Unrecoverable %* = pixels clipped
   in **every** input: no method can bring their detail back, it can only repaint them.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Synthetic result (clipped %) |
|-----|-----------|--------------|--------------------|
| `debevec` | Debevec merge (baseline) | Undo the camera gamma (`crf`), `cv2.createMergeDebevec` → float radiance map, `cv2.createTonemapReinhard` → 8-bit | 36.9 → **0.3** |
| `mertens` | Mertens fusion | `cv2.createMergeMertens`: per-pixel weights for contrast, saturation, well-exposedness, blended with Laplacian pyramids; no times, no response curve | 36.9 → 12.0 |
| `single` | Single-shot pseudo-HDR | Middle shot only: split log-luminance into a `cv2.bilateralFilter` base + detail, compress the base 4 : 1, keep the detail | 36.9 → 13.7, but 36.9 % unrecoverable |

**Discussion.** Debevec builds a physically meaningful radiance map (each pixel = a weighted average of
`linear(value) / time` over the shots, ignoring values near 0 and 255), so it needs correct exposure times and
a camera response; it then needs a separate tone-mapping step, and that step decides the look. I use the known
gamma response by default: `"crf": "calibrate"` recovers the response with Debevec & Malik's least squares
instead, but with only three synthetic shots it is poorly constrained and tints the sky green, a nice lesson
in why the original paper used many exposures. Mertens skips physics: it chooses, pixel by pixel, how much to
trust each shot and blends them in a Laplacian pyramid so the seams vanish. It needs no times, is fast and
looks natural, but it keeps the sun's halo bright (most of its 12 %). Single-shot tone mapping makes one photo
*look* HDR by lifting the shadows (the wall gets more than 2× brighter) while compressing the highlights, but the
36.9 % of the sky that was already white stays detail-less. For a phone app I would ship Mertens; for anything
that needs real radiance (e.g. measuring glare), Debevec.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/hdr_fusion/requirements.txt
python -m projects.hdr_fusion.main projects/hdr_fusion/samples/1_dark.jpg projects/hdr_fusion/samples/2_mid.jpg projects/hdr_fusion/samples/3_bright.jpg --variant debevec
python -m projects.hdr_fusion.main projects/hdr_fusion/samples/2_mid.jpg --variant single
```
Outputs go to `outputs/hdr_fusion/`. Tests: `pytest projects/hdr_fusion`.
Regenerate the synthetic bracket with `python -m projects.hdr_fusion.samples.make_sample`.

## What I learned
Debevec's method needs exposure times and a camera response but gives a physically meaningful radiance map, while Mertens skips the physics and still looks natural. Seeing the response calibration go wrong with only three shots showed me why the original paper used many exposures.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
