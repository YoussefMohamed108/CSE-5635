# Document & ID Scanner

> CSE381/CSE5635 Computer Vision portfolio · project 01 · catalog #1 · Tier 1 · Foundational
> **Status: working (reference implementation)** · [Live demo](https://cse-5635.vercel.app/p/document-scanner)

Turns an angled phone photo of a page or ID card into a flat, rectified scan (the CamScanner problem),
so notes and documents can be digitised with nothing but a phone.

| Detected page | Scan |
|---|---|
| ![detected](../../web/public/samples/document-scanner/detected.jpg) | ![scan](../../web/public/samples/document-scanner/scan.jpg) |

## Result
_TODO after testing on real photos: e.g. "Corners auto-detected on 46/50 photos (92%)"._
On the bundled synthetic sample the detected corners are within 12 px of ground truth (see tests).

## How it works
1. Downscale to 1000 px, grayscale, Gaussian blur, **Canny** edges, dilate to close gaps.
2. Take the largest external contours and keep the first that **approximates to 4 convex corners**
   (fallback: rotated bounding box of the biggest blob, then the full image).
3. Order corners TL/TR/BR/BL, estimate output size from edge lengths, compute the **homography**
   and `warpPerspective` the full-resolution photo.
4. Optional **adaptive threshold** for a clean black-and-white "scanned" look.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/document_scanner/requirements.txt
python -m projects.document_scanner.main projects/document_scanner/samples/synthetic_page.jpg --mode bw
```
Outputs go to `outputs/document_scanner/`. Run the tests with `pytest projects/document_scanner`.

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
