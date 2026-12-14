"""Build ``hog_svm_fonts.npz``: the bootstrap HOG + linear SVM used before any dataset is downloaded.

The 28 isolated Arabic letters (AHCD class order) are rendered with every Arabic-capable font found,
then augmented (rotation, scale, shift, shear, stroke thickness) to imitate handwriting variation and
normalised to 32x32 (white ink on black, the AHCD convention). A linear SVM is fitted on their HOG features
and only its weights are saved (W: 28x324, b: 28), plus a few example glyphs per letter for the tests and demo.
Needs Pillow and scikit-learn (requirements-train.txt). Run once on a machine with Arabic fonts:

    python -m projects.arabic_ocr.samples.make_bank

Printed fonts are not handwriting, so treat this bank as a bootstrap only: ``train.py`` replaces it with
real AHCD handwriting (models/hog_svm_ahcd.npz), and the README numbers come from that.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from projects.arabic_ocr.core import LETTERS, hog_features, normalize_glyph

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
]
PER_FONT = 24  # augmented copies per letter per font


def render(char: str, font_path: str, size: int = 96) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont  # dev-only dependency

    font = ImageFont.truetype(font_path, size)
    img = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(img).text((size // 2, size // 3), char, fill=255, font=font)
    return np.array(img)


def augment(glyph: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = glyph.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12), rng.uniform(0.85, 1.1))
    M[:, 2] += rng.uniform(-4, 4, 2)
    M[0, 1] += rng.uniform(-0.15, 0.15)  # shear: slanted handwriting
    out = cv2.warpAffine(glyph, M, (w, h))
    k = int(rng.integers(0, 3))
    if k:
        op = cv2.dilate if rng.random() < 0.6 else cv2.erode
        out = op(out, np.ones((k + 1, k + 1), np.uint8))
    return out


def main() -> None:
    fonts = [f for f in FONT_CANDIDATES if Path(f).exists()]
    rng = np.random.default_rng(0)
    images, labels = [], []
    for font in fonts:
        tofu = render("\u0378", font)  # an unassigned codepoint renders as the "missing glyph" box
        for ci, (char, _) in enumerate(LETTERS):
            base = render(char, font)
            if base.max() == 0 or np.array_equal(base, tofu):
                continue  # font has no glyph for this letter (blank or the "missing glyph" box)
            for _ in range(PER_FONT):
                images.append(normalize_glyph(augment(base, rng), ink_is_white=True))
                labels.append(ci)
    from sklearn.svm import LinearSVC

    images, labels = np.stack(images), np.array(labels)
    order = np.random.default_rng(1).permutation(len(labels))
    images, labels = images[order], labels[order]
    split = int(0.8 * len(labels))
    X = hog_features(images)
    svm = LinearSVC(C=0.5, max_iter=5000).fit(X[:split], labels[:split])
    print(f"held-out accuracy on augmented font glyphs: {svm.score(X[split:], labels[split:]):.3f}")
    svm = LinearSVC(C=0.5, max_iter=5000).fit(X, labels)
    examples = np.stack([images[labels == c][:2] for c in range(len(LETTERS))]).reshape(-1, 32, 32)
    out = Path(__file__).with_name("hog_svm_fonts.npz")
    np.savez_compressed(out, W=svm.coef_.astype(np.float32), b=svm.intercept_.astype(np.float32),
                        examples=examples, example_labels=np.repeat(np.arange(len(LETTERS)), 2))
    print(f"wrote {out} ({len(images)} glyphs from {len(fonts)} fonts)")


if __name__ == "__main__":
    main()
