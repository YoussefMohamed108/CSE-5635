# Document & ID Scanner

> CSE381/CSE5635 Computer Vision portfolio · catalog #01 · Tier 1 · Foundational
> **Status: working** · **[Live demo](https://cv237239.vercel.app/p/document-scanner)**

Turns an angled phone photo of a page or ID card into a flat, rectified scan (the CamScanner problem),
so notes and documents can be digitised with nothing but a phone.

| Detected page | Scan |
|---|---|
| ![detected](../../web/public/samples/document-scanner/detected.jpg) | ![scan](../../web/public/samples/document-scanner/scan.jpg) |

## Result
On the bundled synthetic sample the detected corners are within 12 px of ground truth (see tests).
_Not yet measured on my own photos: every number above is reproducible from the synthetic samples, and you can try your own image on the [live demo](https://cv237239.vercel.app/p/document-scanner)._

## How it works
1. Downscale to 1000 px, grayscale, Gaussian blur, **Canny** edges, dilate to close gaps.
2. Take the largest external contours and keep the first that **approximates to 4 convex corners**
   (fallback: rotated bounding box of the biggest blob, then the full image).
3. Order corners TL/TR/BR/BL, estimate output size from edge lengths, compute the **homography**
   and `warpPerspective` the full-resolution photo.
4. Optional **adaptive threshold** for a clean black-and-white "scanned" look.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on the synthetic sample |
|-----|-----------|--------------|--------------------------------|
| `contour` | Contour (baseline) | Largest contour that approximates to 4 convex corners | Corners within 12 px of truth |
| `hough` | Hough corners | Corners are intersections of the outermost near-horizontal and near-vertical Hough lines | Corners within 15 px; still rectifies with a corner covered |
| `receipt` | Receipt mode | Same corners, but the scan divides by a blurred background before Otsu thresholding | Clean binary scan under uneven light |

The contour baseline is the most precise when all four corners are visible, but it needs a closed outline: a thumb over a corner or a torn page breaks the 4-point approximation and it falls back to a loose bounding box. The Hough variation only needs each edge to be mostly visible, so it handles covered corners, at the cost of a few pixels of accuracy and confusion when the background has strong straight lines (tables, tiles). Receipt mode changes the output stage rather than detection: dividing by the background flattens shadows that adaptive thresholding turns into black blotches, which matters most for long receipts shot under a desk lamp. I would ship the Hough corners with contour as a cross-check, and receipt mode as the output stage for anything printed on thin paper.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/document_scanner/requirements.txt
python -m projects.document_scanner.main projects/document_scanner/samples/synthetic_page.jpg --variant hough --mode bw
```
Outputs go to `outputs/document_scanner/`. Run the tests with `pytest projects/document_scanner`.

## What I learned
Finding the page is the hard part; the perspective warp itself is a single call once the four corners are right. Having two corner finders (contours and Hough lines) taught me that the best method depends on what can go wrong in the photo, not on which is more accurate in the ideal case.

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
