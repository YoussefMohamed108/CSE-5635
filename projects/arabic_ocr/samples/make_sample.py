"""Sample inputs for the demo and tests, built from the example glyphs stored in hog_svm_fonts.npz.

    letter_sample.png   one letter, dark ink on light paper (like a phone photo of a notebook)
    word_sample.png     the word "كتب" (k-t-b, "he wrote") written as separated letters, right-to-left

Replace them with photos of your own handwriting for any reported result.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent


def _examples() -> tuple[np.ndarray, np.ndarray]:
    d = np.load(HERE / "hog_svm_fonts.npz")
    return d["examples"], d["example_labels"]


def paper(glyph: np.ndarray, scale: int = 4, pad: int = 20) -> np.ndarray:
    """White ink-on-black 32x32 glyph -> enlarged dark ink on slightly uneven light paper (BGR)."""
    big = cv2.resize(glyph, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    shade = np.linspace(235, 210, big.shape[1], dtype=np.float32)[None, :]
    img = shade - (big.astype(np.float32) / 255.0) * (shade - 40)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def letter_sample(cls: int = 21, which: int = 0) -> np.ndarray:
    ex, lab = _examples()
    return paper(ex[lab == cls][which])


def word_sample(classes: tuple[int, ...] = (21, 2, 1), gap: int = 6) -> np.ndarray:
    """Letters given in reading order; laid out right-to-left like Arabic is written."""
    ex, lab = _examples()
    glyphs = [ex[lab == c][0] for c in classes]
    row = [glyphs[0]]
    for g in glyphs[1:]:
        row = [g, np.zeros((32, gap), np.uint8)] + row  # each next letter goes to the left
    return paper(np.hstack(row))


if __name__ == "__main__":
    cv2.imwrite(str(HERE / "letter_sample.png"), letter_sample())
    cv2.imwrite(str(HERE / "word_sample.png"), word_sample())
    print("wrote letter_sample.png, word_sample.png")
