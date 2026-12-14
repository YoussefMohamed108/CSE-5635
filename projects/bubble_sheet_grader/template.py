"""The bubble-sheet layout, shared by the grader and by the sheet generator.

Print ``samples/template.png`` (A4, portrait), let volunteers fill it with a dark pen or pencil, and
photograph it from above so all four black corner squares are visible.

Everything is in *template pixels* (850 x 1100, about 100 dpi on A4). After the photo is rectified
onto this canvas, bubble centres are known exactly, so reading the sheet is just measuring ink.
"""

from __future__ import annotations

import cv2
import numpy as np

SHEET_W, SHEET_H = 850, 1100
MARKER = 50  # side of the black corner squares
MARKER_TOPLEFTS = [(40, 40), (SHEET_W - 40 - MARKER, 40), (SHEET_W - 40 - MARKER, SHEET_H - 40 - MARKER),
                   (40, SHEET_H - 40 - MARKER)]  # TL, TR, BR, BL
MARKER_CENTRES = np.float32([[x + MARKER / 2, y + MARKER / 2] for x, y in MARKER_TOPLEFTS])

CHOICES = "ABCDE"
N_QUESTIONS = 30
ROWS_PER_COLUMN = 15
COLUMN_X = (170, 520)  # x of choice A in each column
FIRST_ROW_Y = 250
ROW_STEP = 50
CHOICE_STEP = 52
BUBBLE_R = 16

DEFAULT_KEY = "BDACEABDCEDABCEACBDEBCADEABCDE"  # 30 answers; pass your own as params["key"]


def bubble_centre(q: int, c: int) -> tuple[int, int]:
    """Centre of choice ``c`` (0 = A) of question ``q`` (0-based), in template pixels."""
    col, row = divmod(q, ROWS_PER_COLUMN)
    return COLUMN_X[col] + c * CHOICE_STEP, FIRST_ROW_Y + row * ROW_STEP


def render_template() -> np.ndarray:
    """The blank printable sheet (BGR)."""
    sheet = np.full((SHEET_H, SHEET_W, 3), 255, np.uint8)
    for x, y in MARKER_TOPLEFTS:
        cv2.rectangle(sheet, (x, y), (x + MARKER, y + MARKER), (0, 0, 0), -1)
    cv2.putText(sheet, "CSE381 Quiz - answer sheet", (130, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(sheet, "Name: ______________________   ID: __________", (130, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 0), 1, cv2.LINE_AA)
    for q in range(N_QUESTIONS):
        x0, y0 = bubble_centre(q, 0)
        cv2.putText(sheet, f"{q + 1:2d}", (x0 - 60, y0 + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        for c, letter in enumerate(CHOICES):
            x, y = bubble_centre(q, c)
            cv2.circle(sheet, (x, y), BUBBLE_R, (110, 110, 110), 1, cv2.LINE_AA)
            # light letters inside the bubbles: visible to people, below the grader's ink threshold
            cv2.putText(sheet, letter, (x - 6, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (185, 185, 185), 1, cv2.LINE_AA)
    return sheet
