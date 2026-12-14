"""Create the printable template and synthetic photographed answer sheets.

    python -m projects.bubble_sheet_grader.samples.make_sample

``synthetic_sheet`` fills bubbles like a student would (dark marks, optional faint or double marks),
then "photographs" the page: perspective warp onto a desk, uneven lighting, blur and noise.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from projects.bubble_sheet_grader.template import (BUBBLE_R, CHOICES, DEFAULT_KEY, N_QUESTIONS, SHEET_H, SHEET_W,
                                                   bubble_centre, render_template)


def random_answers(skill: float, rng: np.random.Generator, key: str = DEFAULT_KEY) -> list[str]:
    """A student who gets each question right with probability ``skill`` ('' = left blank)."""
    out = []
    for q in range(N_QUESTIONS):
        if rng.random() < 0.03:
            out.append("")
        elif rng.random() < skill:
            out.append(key[q])
        else:
            out.append(str(rng.choice([c for c in CHOICES if c != key[q]])))
    return out


def fill_sheet(answers: list[str], faint: dict[int, str] | None = None, double: dict[int, str] | None = None,
               seed: int = 0) -> np.ndarray:
    """Draw pen marks on a blank template. ``faint``/``double`` map question index -> extra letter."""
    rng = np.random.default_rng(seed)
    sheet = render_template()

    def mark(q: int, letter: str, shade: int) -> None:
        x, y = bubble_centre(q, CHOICES.index(letter))
        jitter = rng.integers(-2, 3, 2)
        r = BUBBLE_R - int(rng.integers(1, 4))
        cv2.circle(sheet, (int(x + jitter[0]), int(y + jitter[1])), r, (shade, shade, shade + 10), -1, cv2.LINE_AA)

    for q, a in enumerate(answers):
        if a and q not in (faint or {}):  # a faint question has only the light mark
            mark(q, a, int(rng.integers(25, 60)))
    for q, a in (faint or {}).items():
        mark(q, a, 165)  # a half-erased or very light pencil mark
    for q, a in (double or {}).items():
        mark(q, a, int(rng.integers(25, 60)))
    return sheet


def photograph(sheet: np.ndarray, seed: int = 0, tilt: float = 1.0) -> np.ndarray:
    """Place the sheet on a desk in perspective, with a light gradient, blur and noise."""
    rng = np.random.default_rng(seed)
    W, H = 1200, 1500
    j = lambda: rng.uniform(-60, 60) * tilt  # noqa: E731
    dst = np.float32([[150 + j(), 120 + j()], [1050 + j(), 150 + j()], [1100 + j(), 1380 + j()], [110 + j(), 1350 + j()]])
    src = np.float32([[0, 0], [SHEET_W, 0], [SHEET_W, SHEET_H], [0, SHEET_H]])
    Hm = cv2.getPerspectiveTransform(src, dst)
    desk = np.full((H, W, 3), (60, 85, 110), np.uint8)
    desk = cv2.add(desk, rng.integers(0, 25, desk.shape, dtype=np.uint8))
    warped = cv2.warpPerspective(sheet, Hm, (W, H))
    mask = cv2.warpPerspective(np.full(sheet.shape[:2], 255, np.uint8), Hm, (W, H))
    desk[mask > 0] = warped[mask > 0]
    yy, xx = np.mgrid[0:H, 0:W]
    light = 0.75 + 0.3 * (xx / W) * (1 - 0.4 * yy / H)  # lamp on the right: one side darker
    img = np.clip(desk * light[..., None] + rng.normal(0, 5, desk.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def synthetic_sheet(skill: float = 0.75, seed: int = 0, faint=None, double=None, tilt: float = 1.0):
    """Returns (photo, the answers that were filled)."""
    rng = np.random.default_rng(seed + 1000)
    answers = random_answers(skill, rng)
    for q, a in (faint or {}).items():
        answers[q] = a  # what the student (probably) meant
    return photograph(fill_sheet(answers, faint, double, seed), seed, tilt), answers


if __name__ == "__main__":
    here = Path(__file__).parent
    cv2.imwrite(str(here / "template.png"), render_template())
    img, _ = synthetic_sheet(seed=0)
    cv2.imwrite(str(here / "sheet_filled.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    img, _ = synthetic_sheet(seed=1, faint={3: "C"}, double={7: "A", 20: "E"})
    cv2.imwrite(str(here / "sheet_ambiguous.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote template.png, sheet_filled.jpg, sheet_ambiguous.jpg")
