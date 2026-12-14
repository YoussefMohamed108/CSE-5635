# Pilgrim ID & Luggage-Tag Rectifier

> CSE381/CSE5635 Computer Vision portfolio · catalog #09 · Tier 2 · Intermediate
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/id-rectifier)**

Rectifies ID cards and luggage tags shot in harsh sun and shadow so their text becomes readable.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: OCR character accuracy before vs after correction._

## How it works
homography rectification → white balance → CLAHE local contrast → (optional) OCR

**Input:** one photo of an ID card or luggage tag in harsh outdoor light
**Data:** Self-captured ID/tag photos under harsh mixed lighting

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `clahe` | CLAHE (baseline) | Local contrast equalisation | _TODO_ |
| `retinex` | Retinex | Multi-scale retinex removes uneven illumination | _TODO_ |
| `grayworld` | Gray-world + gamma | Global white balance and gamma only | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/id_rectifier/requirements.txt
python -m projects.id_rectifier.main projects/id_rectifier/samples/example.jpg --variant clahe
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
